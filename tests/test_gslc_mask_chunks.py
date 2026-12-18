import h5py
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS

from disp_nisar.ionosphere import gslc_mask
from disp_nisar.ionosphere._main_diff_io import Grid
from disp_nisar.ionosphere.gslc_mask import (
    ChunkReader,
    prepare_gslc_mask_cache,
    prepare_gslc_mask_caches,
)

STORAGE = {
    "gzip_shuffle": {"chunks": (64, 48), "compression": "gzip", "shuffle": True},
    "gzip": {"chunks": (64, 48), "compression": "gzip", "compression_opts": 1},
    "chunked_raw": {"chunks": (64, 48)},
    "contiguous": {},
}


def _codes(shape, seed=0):
    rng = np.random.default_rng(seed)
    a = np.ones(shape, np.uint8)
    a[:, : shape[1] // 5] = 255
    a[rng.random(shape) < 0.01] = 0
    a[shape[0] // 2 :, shape[1] // 2 :] = 2
    return a


def _write_mask(group, data, storage, holes=True):
    ds = group.create_dataset(
        "mask", shape=data.shape, dtype="u1", fillvalue=255, **STORAGE[storage]
    )
    if holes and ds.chunks is not None:
        ch, cw = ds.chunks
        for r in range(0, data.shape[0], ch):
            for c in range(0, data.shape[1], cw):
                if (r // ch + c // cw) % 3:
                    ds[r : r + ch, c : c + cw] = data[r : r + ch, c : c + cw]
        expected = np.full(data.shape, 255, np.uint8)
        expected[...] = ds[...]
        return ds, expected
    ds[...] = data
    return ds, data


@pytest.mark.parametrize("storage", list(STORAGE))
@pytest.mark.parametrize(
    "rows, cols",
    [
        (slice(0, 200), slice(0, 150)),
        (slice(17, 130), slice(5, 101)),
        (slice(190, 200), slice(140, 150)),
        (slice(63, 65), slice(47, 49)),
        (slice(10, 10), slice(0, 5)),
    ],
)
def test_chunk_reader_matches_h5py(tmp_path, storage, rows, cols):
    with h5py.File(tmp_path / "m.h5", "w") as h:
        ds, expected = _write_mask(h, _codes((200, 150)), storage)
        reader = ChunkReader(ds)
        assert reader.direct == (storage != "contiguous")
        np.testing.assert_array_equal(reader[rows, cols], expected[rows, cols])


def test_chunk_reader_inflates_repeated_payload_once(tmp_path, monkeypatch):
    calls = []
    real = gslc_mask.zlib.decompress
    monkeypatch.setattr(
        gslc_mask.zlib, "decompress", lambda b: calls.append(1) or real(b)
    )
    with h5py.File(tmp_path / "m.h5", "w") as h:
        ds, _ = _write_mask(h, np.ones((256, 192), np.uint8), "gzip", holes=False)
        np.testing.assert_array_equal(ChunkReader(ds)[:, :], 1)
    assert len(calls) == 1


def _gslc(path, data, storage, dx=5.0):
    with h5py.File(path, "w") as h:
        g = h.create_group("/science/LSAR/GSLC/grids/frequencyA")
        ny, nx = data.shape
        g["xCoordinates"] = 500000.0 + dx / 2 + dx * np.arange(nx)
        g["yCoordinates"] = 4000000.0 - dx / 2 - dx * np.arange(ny)
        p = g.create_dataset("projection", data=32611)
        p.attrs["spatial_ref"] = CRS.from_epsg(32611).to_wkt()
        _write_mask(g, data, storage)


def _target(factor=8, shape=(200, 150), dx=5.0):
    return Grid(
        shape[0] // factor,
        shape[1] // factor,
        CRS.from_epsg(32611),
        Affine(dx * factor, 0, 500000.0, 0, -dx * factor, 4000000.0),
    )


def _read(paths):
    out = {}
    for name, p in paths.items():
        with rasterio.open(p) as src:
            out[name] = src.read(1)
    return out


@pytest.mark.parametrize("mode", ["all_valid", "nearest"])
def test_cache_identical_to_h5py_slicing(tmp_path, monkeypatch, mode):
    src = tmp_path / "gslc_20251101.h5"
    _gslc(src, _codes((200, 150)), "gzip_shuffle")
    fast = _read(prepare_gslc_mask_cache(src, "A", _target(), tmp_path / "f", mode))
    monkeypatch.setattr(gslc_mask, "ChunkReader", lambda d: d)
    slow = _read(prepare_gslc_mask_cache(src, "A", _target(), tmp_path / "s", mode))
    for name in ("valid", "inside"):
        np.testing.assert_array_equal(fast[name], slow[name])
    assert fast["valid"].any() and not fast["valid"].all()


def test_parallel_caches_match_serial(tmp_path):
    jobs = {}
    for k, day in enumerate(("20251101", "20251113", "20251125")):
        src = tmp_path / f"gslc_{day}.h5"
        _gslc(src, _codes((200, 150), seed=k), "gzip_shuffle")
        jobs[day, "A"] = (src, "A")
    kw = {"grid": _target(), "mode": "all_valid", "tile_size": 8}
    serial = prepare_gslc_mask_caches(jobs, 1, cache=tmp_path / "s", **kw)
    parallel = prepare_gslc_mask_caches(jobs, 3, cache=tmp_path / "p", **kw)
    assert serial.keys() == parallel.keys() == jobs.keys()
    for key in jobs:
        a, b = _read(serial[key]), _read(parallel[key])
        for name in ("valid", "inside"):
            np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize(
    "rows, cols",
    [
        ([0, 6, 12, 18], [3, 9, 15]),
        ([0, 5, 12, 13], [3, 4, 15]),
    ],
)
@pytest.mark.parametrize("overlap", [0, 1])
def test_block_sums_match_brute_force(rows, cols, overlap):
    a = np.random.default_rng(1).random((20, 18)) < 0.7
    r0, c0 = np.array(rows[:-1]), np.array(cols[:-1])
    r1, c1 = np.array(rows[1:]) + overlap, np.array(cols[1:]) + overlap
    expected = np.array(
        [[a[y0:y1, x0:x1].sum() for x0, x1 in zip(c0, c1)] for y0, y1 in zip(r0, r1)]
    )
    np.testing.assert_array_equal(gslc_mask._sums(a, r0, r1, c0, c1), expected)
