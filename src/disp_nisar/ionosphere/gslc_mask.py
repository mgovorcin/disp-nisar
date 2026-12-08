"""Reduce GSLC masks directly to looked IFG grids using bounded HDF5 reads."""

from __future__ import annotations

import zlib
from pathlib import Path

import h5py
import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS

from ._main_diff_io import (
    Grid,
    check_reduction,
    windows,
)


def _intervals(origin, step, dst_origin, dst_step, n):
    edges = (dst_origin + np.arange(n + 1) * dst_step - origin) / step
    rounded = np.rint(edges)
    edges = np.where(np.abs(edges - rounded) < 1e-6, rounded, edges)
    return (
        np.floor(np.minimum(edges[:-1], edges[1:])).astype(int),
        np.ceil(np.maximum(edges[:-1], edges[1:])).astype(int),
    )


def _tiles(lo, hi):
    return bool(np.all(hi > lo) and np.all(lo[1:] == hi[:-1]))


def _sums(a, r0, r1, c0, c1):
    if _tiles(r0, r1) and _tiles(c0, c1):
        a = a[r0[0] : r1[-1], c0[0] : c1[-1]]
        rows = np.add.reduceat(a, r0 - r0[0], axis=0, dtype=np.int32)
        return np.add.reduceat(rows, c0 - c0[0], axis=1, dtype=np.int64)
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.int64)
    np.cumsum(a, axis=0, dtype=np.int64, out=ii[1:, 1:])
    np.cumsum(ii[1:, 1:], axis=1, out=ii[1:, 1:])
    return (
        ii[r1[:, None], c1]
        - ii[r0[:, None], c1]
        - ii[r1[:, None], c0]
        + ii[r0[:, None], c0]
    )


class ChunkReader:
    """Read 2-D regions of a chunked, gzip-compressed uint8 HDF5 dataset.

    Chunks are fetched with ``read_direct_chunk`` and inflated with ``zlib``;
    identical compressed payloads are inflated once. Unallocated chunks read as
    the dataset fill value. Datasets with any other storage fall back to h5py
    slicing.
    """

    def __init__(self, dataset, cache_mb: int = 256):
        """Wrap ``dataset``, caching up to ``cache_mb`` of inflated chunks."""
        self.dataset = dataset
        self.shape = dataset.shape
        self.dtype = dataset.dtype
        self.name = dataset.name
        self.direct = (
            dataset.ndim == 2
            and dataset.chunks is not None
            and dataset.dtype.itemsize == 1
            and dataset.compression in (None, "gzip")
            and not dataset.fletcher32
            and not dataset.scaleoffset
            and set(dataset._filters) <= {"gzip", "shuffle"}
        )
        if not self.direct:
            return
        self.chunks = dataset.chunks
        plist = dataset.id.get_create_plist()
        filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
        self.gzip_bit = (
            1 << filters.index(h5py.h5z.FILTER_DEFLATE)
            if h5py.h5z.FILTER_DEFLATE in filters
            else 0
        )
        fill = dataset.fillvalue
        self.fill = np.full(self.chunks, 0 if fill is None else fill, self.dtype)
        self.allocated = set()
        dataset.id.chunk_iter(lambda info: self.allocated.add(info.chunk_offset))
        self.cache: dict[bytes, np.ndarray] = {}
        self.cache_limit = max(1, cache_mb * 1024**2 // self.fill.nbytes)

    def _chunk(self, offset):
        if offset not in self.allocated:
            return self.fill
        mask, payload = self.dataset.id.read_direct_chunk(offset)
        chunk = self.cache.get(payload)
        if chunk is None:
            inflate = self.gzip_bit and not mask & self.gzip_bit
            raw = zlib.decompress(payload) if inflate else payload
            chunk = np.frombuffer(raw, self.dtype).reshape(self.chunks)
            if len(self.cache) >= self.cache_limit:
                self.cache.clear()
            self.cache[payload] = chunk
        return chunk

    def __getitem__(self, key):
        if not self.direct:
            return self.dataset[key]
        rows, cols = key
        r0, r1, _ = rows.indices(self.shape[0])
        c0, c1, _ = cols.indices(self.shape[1])
        out = np.empty((max(r1 - r0, 0), max(c1 - c0, 0)), self.dtype)
        ch, cw = self.chunks
        for cr in range(r0 // ch * ch, r1, ch):
            for cc in range(c0 // cw * cw, c1, cw):
                chunk = self._chunk((cr, cc))
                ya, yb = max(r0, cr), min(r1, cr + ch)
                xa, xb = max(c0, cc), min(c1, cc + cw)
                out[ya - r0 : yb - r0, xa - c0 : xb - c0] = chunk[
                    ya - cr : yb - cr, xa - cc : xb - cc
                ]
        return out


def reduce_gslc_mask(dataset, source: Grid, target: Grid, mode: str, tile_size: int):
    """Yield window, valid donor, and footprint arrays without a native-sized read.

    Raw GSLC codes: 1..254 valid subswath IDs, 0 invalid inside, 255 outside.
    Reduced output masks are binary; raw GSLC masks are not.
    all_valid includes every native pixel with positive-area overlap.
    """
    check_reduction(source, target)
    if mode not in ("all_valid", "nearest"):
        raise ValueError(f"Unknown reduction: {mode}")
    st, dt = source.transform, target.transform
    y0, y1 = _intervals(st.f, st.e, dt.f, dt.e, target.height)
    x0, x1 = _intervals(st.c, st.a, dt.c, dt.a, target.width)
    for win in windows(target, tile_size):
        r, c, h, w = map(int, (win.row_off, win.col_off, win.height, win.width))
        a0, a1 = y0[r : r + h], y1[r : r + h]
        b0, b1 = x0[c : c + w], x1[c : c + w]
        if mode == "nearest":
            a0 = np.floor(
                (dt.f + (np.arange(r, r + h) + 0.5) * dt.e - st.f) / st.e
            ).astype(int)
            b0 = np.floor(
                (dt.c + (np.arange(c, c + w) + 0.5) * dt.a - st.c) / st.a
            ).astype(int)
            a1, b1 = a0 + 1, b0 + 1
        ly, hy = np.clip(a0, 0, source.height), np.clip(a1, 0, source.height)
        lx, hx = np.clip(b0, 0, source.width), np.clip(b1, 0, source.width)
        ry, ey, cx, ex = int(ly.min()), int(hy.max()), int(lx.min()), int(hx.max())
        good: np.ndarray = np.zeros((h, w), bool)
        inside = good.copy()
        if ey > ry and ex > cx:
            a = np.asarray(dataset[ry:ey, cx:ex])
            if a.dtype != np.uint8 and (
                not np.issubdtype(a.dtype, np.integer) or np.any((a < 0) | (a > 255))
            ):
                values = np.unique(a)
                raise ValueError(
                    f"Expected uint8 GSLC subswath codes; got dtype={a.dtype}, "
                    f"values={values[:20].tolist()} in {dataset.name}, "
                    f"rows={ry}:{ey}, cols={cx}:{ex}"
                )
            valid = (a > 0) & (a < 255)
            args = ly - ry, hy - ry, lx - cx, hx - cx
            area = (a1 - a0)[:, None] * (b1 - b0)[None, :]
            good = (_sums(valid, *args) == area) & (area > 0)
            inside = _sums(a != 255, *args) > 0
        yield win, good, inside


def prepare_gslc_mask_cache(
    source: Path,
    band: str,
    grid: Grid,
    cache: Path,
    mode: str = "all_valid",
    tile_size: int = 256,
    work_mb: int = 128,
    resume: bool = True,
) -> dict[str, Path]:
    """Write date/frequency masks; reuse existing files when resume is enabled."""
    if band not in ("A", "B"):
        raise ValueError("band must be A or B")
    from opera_utils import get_dates

    date = get_dates(source)[0].strftime("%Y%m%d")
    cache.mkdir(parents=True, exist_ok=True)
    outputs = {n: cache / f"{date}_{band}_{n}.tif" for n in ("valid", "inside")}
    if resume and all(p.is_file() for p in outputs.values()):
        return outputs
    temporary = {n: p.with_name(f"{p.stem}.partial.tif") for n, p in outputs.items()}
    with h5py.File(source, "r", rdcc_nbytes=16 * 1024**2) as h:
        g = h[f"/science/LSAR/GSLC/grids/frequency{band}"]
        x, y = np.asarray(g["xCoordinates"]), np.asarray(g["yCoordinates"])
        if min(len(x), len(y)) < 2 or g["mask"].shape != (len(y), len(x)):
            raise ValueError("Invalid GSLC coordinate/mask dimensions")
        dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
        if not (np.allclose(np.diff(x), dx) and np.allclose(np.diff(y), dy)):
            raise ValueError("Nonuniform GSLC coordinates")
        proj = g["projection"]
        wkt = proj.attrs.get("spatial_ref", proj.attrs.get("crs_wkt"))
        if isinstance(wkt, bytes):
            wkt = wkt.decode()
        crs = CRS.from_wkt(wkt) if wkt is not None else CRS.from_epsg(int(proj[()]))
        native = Grid(
            len(y), len(x), crs, Affine(dx, 0, x[0] - dx / 2, 0, dy, y[0] - dy / 2)
        )
        check_reduction(native, grid)
        ratio = abs(grid.transform.a / dx * grid.transform.e / dy)
        tile = max(1, min(tile_size, int(np.sqrt(work_mb * 1024**2 / (64 * ratio)))))
        with (
            rasterio.open(temporary["valid"], "w", **grid.profile("uint8")) as vd,
            rasterio.open(temporary["inside"], "w", **grid.profile("uint8")) as fd,
        ):
            for win, valid, inside in reduce_gslc_mask(
                ChunkReader(g["mask"]), native, grid, mode, tile
            ):
                vd.write(valid.astype("uint8"), 1, window=win)
                fd.write(inside.astype("uint8"), 1, window=win)
    for name in outputs:
        temporary[name].replace(outputs[name])
    return outputs


def _prepare_one(kwargs):
    return prepare_gslc_mask_cache(**kwargs)


def prepare_gslc_mask_caches(
    jobs: dict, n_workers: int = 1, **kwargs
) -> dict[object, dict[str, Path]]:
    """Run `prepare_gslc_mask_cache` for each ``key: (source, band)`` in ``jobs``.

    Uses ``n_workers`` spawned processes; ``kwargs`` are passed to every call.
    """
    calls = {k: dict(source=s, band=b, **kwargs) for k, (s, b) in jobs.items()}
    if n_workers <= 1 or len(calls) <= 1:
        return {k: _prepare_one(c) for k, c in calls.items()}
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(
        min(n_workers, len(calls)), mp_context=mp.get_context("spawn")
    ) as ex:
        futures = {k: ex.submit(_prepare_one, c) for k, c in calls.items()}
        return {k: f.result() for k, f in futures.items()}
