"""Coarse unwrapping of the double difference D = A * conj(B).

The ionosphere is smooth, so D carries no information below a few hundred meters,
while every cycle error in D costs f_A f_B / (f_B^2 - f_A^2), about 11.7 cycles of
ionosphere. Unwrapping D on a grid d_looks times coarser than the B grid removes most
of the D noise first and leaves fewer places for a cycle error to start. A keeps its
native grid: its scale factor is only about 0.51.

Only donor pixels contribute to a coarse block; the 1+0j interior placeholders that
pair preparation writes never do. The unwrapped coarse D is filled by nearest neighbor
inside the coarse footprint, upsampled bilinearly to the B grid, and the donor mask is
reduced to the pixels where D has a value.

With `d_method="wrapped"` the coarse D is not unwrapped: its donor phasors are
smoothed by a normalized Gaussian and the phase is read about their circular mean
(`filter_wrapped`). This holds while D varies by less than half a cycle across the
frame, which is the usual case at the ionosphere's scale. `d_method="auto"` checks
that (`wrapped_is_safe`); a pair that fails is retried with a planar ramp estimated
from the wrapped phase removed (`estimate_ramp`), and is unwrapped only if that also
fails. The path taken is written to `D_path.txt` and published with the pair.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
from affine import Affine
from dolphin import io
from dolphin.utils import take_looks
from dolphin.workflows.config import UnwrapOptions
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

from ._main_diff_io import Grid
from .options import IonosphereOptions
from .utils import WORKING_TIFF_OPTIONS

logger = logging.getLogger(__name__)


def _block_sum(values: np.ndarray, looks: int) -> np.ndarray:
    """Sum over looks-by-looks blocks, counting the padded edge as zero."""
    return take_looks(values, looks, looks, func_type="nansum", edge_strategy="pad")


def coarse_grid(grid: Grid, looks: int) -> Grid:
    """Return the grid `looks` times coarser that shares the fine grid's origin."""
    return Grid(
        -(-grid.height // looks),
        -(-grid.width // looks),
        grid.crs,
        grid.transform * Affine.scale(looks),
    )


def reduce_pair_d(
    z: np.ndarray,
    donor: np.ndarray,
    cor: np.ndarray,
    sim: np.ndarray,
    inside: np.ndarray,
    looks: int,
    min_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce one prepared pair's D layers by phasor averaging over donor pixels.

    Parameters
    ----------
    z, cor, sim : np.ndarray
        Prepared D interferogram, correlation, and similarity on the B grid.
    donor, inside : np.ndarray
        Prepared donor and footprint masks.
    looks : int
        Reduction factor along both axes.
    min_fraction : float
        Smallest donor fraction of a block that still counts as an observation.

    Returns
    -------
    tuple[np.ndarray, ...]
        Coarse interferogram, correlation, similarity, donor, and footprint. The
        interferogram holds unit phasors at coarse donors, 1+0j elsewhere inside the
        footprint, and 0 outside it, as the prepared pairs do.

    """
    count = _block_sum(donor.astype(np.float64), looks)
    denominator = np.maximum(count, 1.0)
    unit = np.zeros(z.shape, dtype=np.complex128)
    np.divide(z, np.abs(z), out=unit, where=donor & (np.abs(z) > 0))
    mean_z = _block_sum(unit, looks) / denominator
    mean_cor = _block_sum(np.where(donor, cor, 0.0), looks) / denominator
    mean_sim = _block_sum(np.where(donor, sim, 0.0), looks) / denominator
    coarse_inside = _block_sum(inside.astype(np.float64), looks) > 0
    magnitude = np.abs(mean_z)
    coarse_donor = (
        (count >= max(1.0, min_fraction * looks * looks))
        & coarse_inside
        & (magnitude > 0)
    )
    ifg = np.where(
        coarse_inside,
        np.where(coarse_donor, mean_z / np.maximum(magnitude, 1e-12), 1 + 0j),
        0,
    ).astype(np.complex64)
    # The block's phasor magnitude is the coherence of the averaged D. Keeping the
    # smaller of it and the mean correlation makes the unwrapper's cost follow the
    # real quality of the coarse pixel.
    coarse_cor = np.where(
        coarse_donor, np.clip(np.minimum(mean_cor, magnitude), 0, 1), 0
    )
    coarse_sim = np.where(coarse_donor, mean_sim, 0)
    return (
        ifg,
        coarse_cor.astype(np.float32),
        coarse_sim.astype(np.float32),
        coarse_donor,
        coarse_inside,
    )


def _zero_padded_gaussian(array: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian filter of `array` padded with zeros beyond its edges, cropped back."""
    return ndimage.gaussian_filter(array, sigma_px, mode="constant", cval=0.0)


def filter_wrapped(
    ifg: np.ndarray,
    donor: np.ndarray,
    inside: np.ndarray,
    sigma_px: float,
) -> np.ndarray:
    """Smooth a wrapped phase by a normalized Gaussian of its donor phasors.

    Parameters
    ----------
    ifg : np.ndarray
        Complex interferogram; only the phase of donor pixels is used.
    donor : np.ndarray
        Pixels that contribute.
    inside : np.ndarray
        Footprint where the result is defined.
    sigma_px : float
        Gaussian standard deviation in pixels.

    Returns
    -------
    np.ndarray
        Phase in radians, continuous about the donors' circular mean (it can leave
        (-pi, pi]), NaN outside `inside` and where no donor is within reach.

    Raises
    ------
    ValueError
        If there is no donor.

    """
    unit = np.zeros(ifg.shape, dtype=np.complex128)
    use = donor & (np.abs(ifg) > 0)
    if not use.any():
        raise ValueError("Wrapped D has no donor phase")
    np.divide(ifg, np.abs(ifg), out=unit, where=use)
    center = unit[use].sum()
    center = center / abs(center) if abs(center) > 0 else 1.0
    unit *= np.conj(center)
    weight = _zero_padded_gaussian(use.astype(np.float64), sigma_px)
    real = _zero_padded_gaussian(unit.real, sigma_px)
    imag = _zero_padded_gaussian(unit.imag, sigma_px)
    smooth = real + 1j * imag
    phase = np.angle(smooth) + np.angle(center)
    defined = inside & (weight > 1e-3) & (np.abs(smooth) > 0)
    return np.where(defined, phase, np.nan).astype(np.float32)


def unwrap_about(
    ifg: np.ndarray, donor: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Unwrap each donor's phase about a continuous reference phase.

    Parameters
    ----------
    ifg : np.ndarray
        Complex interferogram.
    donor : np.ndarray
        Pixels that keep a value.
    reference : np.ndarray
        Continuous phase in radians, such as the output of `filter_wrapped`.

    Returns
    -------
    np.ndarray
        `reference` plus the donor phase relative to it wrapped into (-pi, pi];
        NaN off the donors and where `reference` is not finite.

    """
    use = donor & (np.abs(ifg) > 0) & np.isfinite(reference)
    ref = np.where(use, reference, 0.0)
    residual = np.angle(ifg * np.exp(-1j * ref))
    return np.where(use, ref + residual, np.nan).astype(np.float32)


def phasor_coherence(ifg: np.ndarray, donor: np.ndarray, sigma_px: float) -> np.ndarray:
    """Magnitude of the normalized Gaussian mean of the donor phasors.

    Parameters
    ----------
    ifg : np.ndarray
        Complex interferogram.
    donor : np.ndarray
        Pixels that contribute.
    sigma_px : float
        Gaussian standard deviation in pixels.

    Returns
    -------
    np.ndarray
        Values in [0, 1]: 1 where the nearby donor phases agree, near 0 where they
        are random; 0 where no donor is within reach.

    """
    use = donor & (np.abs(ifg) > 0)
    unit = np.zeros(ifg.shape, dtype=np.complex128)
    np.divide(ifg, np.abs(ifg), out=unit, where=use)
    weight = _zero_padded_gaussian(use.astype(np.float64), sigma_px)
    real = _zero_padded_gaussian(unit.real, sigma_px)
    imag = _zero_padded_gaussian(unit.imag, sigma_px)
    smooth = real + 1j * imag
    out = np.zeros(ifg.shape, dtype=np.float64)
    np.divide(np.abs(smooth), weight, out=out, where=weight > 1e-3)
    return np.clip(out, 0.0, 1.0)


def wrapped_is_safe(
    phase: np.ndarray,
    donor: np.ndarray,
    max_cycles: float,
    coherent: np.ndarray | None = None,
    min_steps: int = 1,
) -> bool:
    """Check that a filtered wrapped phase did not wrap.

    Parameters
    ----------
    phase : np.ndarray
        Output of `filter_wrapped`.
    donor : np.ndarray
        Pixels whose spread is tested.
    max_cycles : float
        Largest allowed departure from the circular mean, in cycles, at the 99.5th
        percentile of the donors.
    coherent : np.ndarray, optional
        Pixels where neighbor steps are tested; all pixels when omitted.
    min_steps : int
        Number of steps that marks a wrap.

    Returns
    -------
    bool
        False if the spread exceeds `max_cycles` or if at least `min_steps` pairs of
        neighboring pixels, both in `coherent`, differ by more than a quarter cycle,
        which a smooth field only does where it wrapped.

    """
    use = donor & np.isfinite(phase)
    if not use.any():
        return False
    center = np.angle(np.exp(1j * phase[use]).mean())
    deviation = np.angle(np.exp(1j * (phase[use] - center)))
    if np.percentile(np.abs(deviation), 99.5) > 2 * np.pi * max_cycles:
        return False
    tested = np.ones(phase.shape, dtype=bool) if coherent is None else coherent
    steps = 0
    for axis in (0, 1):
        pair = np.diff(tested.astype(np.int8), axis=axis) == 0
        pair &= np.take(tested, range(1, phase.shape[axis]), axis=axis)
        with np.errstate(invalid="ignore"):
            step = np.abs(np.diff(phase, axis=axis))
        steps += int(np.count_nonzero(pair & (step > np.pi / 2)))
    return steps < min_steps


def estimate_ramp(ifg: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """Planar phase ramp from the mean phase step between neighboring donors.

    Parameters
    ----------
    ifg : np.ndarray
        Complex interferogram.
    donor : np.ndarray
        Pixels that contribute.

    Returns
    -------
    np.ndarray
        Ramp in radians on the grid of `ifg`, zero at the first pixel.

    """
    unit = np.zeros(ifg.shape, dtype=np.complex128)
    use = donor & (np.abs(ifg) > 0)
    np.divide(ifg, np.abs(ifg), out=unit, where=use)
    step_x = np.angle(
        (unit[:, 1:] * np.conj(unit[:, :-1]))[use[:, 1:] & use[:, :-1]].sum()
    )
    step_y = np.angle(
        (unit[1:, :] * np.conj(unit[:-1, :]))[use[1:, :] & use[:-1, :]].sum()
    )
    rows, cols = np.mgrid[: ifg.shape[0], : ifg.shape[1]]
    return step_y * rows + step_x * cols


def auto_wrapped(
    ifg: np.ndarray,
    donor: np.ndarray,
    inside: np.ndarray,
    sigma_px: float,
    max_cycles: float,
    min_coherence: float = 0.3,
    min_steps: int = 10,
    min_density: float = 0.5,
) -> tuple[np.ndarray | None, str]:
    """Filter D wrapped if that is safe, else with a ramp removed, else give up.

    Neighbor steps are tested only where `phasor_coherence` exceeds `min_coherence`
    and the Gaussian-weighted share of donors around the pixel is at least
    `min_density`; a wrap needs at least `min_steps` of them (see `wrapped_is_safe`).

    Returns
    -------
    tuple[np.ndarray | None, str]
        The continuous phase (None when neither is safe) and the path taken:
        "wrapped", "wrapped_ramp", or "unwrap".

    """
    phase = filter_wrapped(ifg, donor, inside, sigma_px)
    supported = (
        _zero_padded_gaussian((donor & (np.abs(ifg) > 0)).astype(np.float64), sigma_px)
        >= min_density
    )
    coherent = (phasor_coherence(ifg, donor, sigma_px) > min_coherence) & supported
    if wrapped_is_safe(phase, donor, max_cycles, coherent, min_steps):
        return phase, "wrapped"
    ramp = estimate_ramp(ifg, donor)
    flat = ifg * np.exp(-1j * ramp)
    residual = filter_wrapped(flat, donor, inside, sigma_px)
    coherent = (phasor_coherence(flat, donor, sigma_px) > min_coherence) & supported
    if wrapped_is_safe(residual, donor, max_cycles, coherent, min_steps):
        return (residual + ramp).astype(np.float32), "wrapped_ramp"
    return None, "unwrap"


def upsample_unwrapped(
    coarse_unw: np.ndarray,
    coarse_inside: np.ndarray,
    coarse: Grid,
    fine: Grid,
    max_fill_px: int = 5,
) -> np.ndarray:
    """Fill the coarse unwrapped D and upsample it bilinearly onto the fine grid.

    Gaps inside the coarse footprint take their nearest value, up to `max_fill_px`
    coarse pixels away; anything further stays NaN.

    Raises
    ------
    ValueError
        If the coarse D has no finite phase.

    """
    finite = np.isfinite(coarse_unw)
    if not finite.any():
        raise ValueError("Coarse D unwrapping produced no finite phase")
    distance, (rows, cols) = ndimage.distance_transform_edt(
        ~finite, return_indices=True
    )
    keep = coarse_inside & (distance <= max_fill_px)
    filled = np.where(keep, coarse_unw[rows, cols], np.nan).astype(np.float32)
    fine_unw = np.full((fine.height, fine.width), np.nan, np.float32)
    reproject(
        filled,
        fine_unw,
        src_transform=coarse.transform,
        src_crs=coarse.crs,
        src_nodata=np.nan,
        dst_transform=fine.transform,
        dst_crs=fine.crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return fine_unw


def unwrap_d_coarse(
    prepared: dict[str, Path],
    folder: Path,
    unwrap_options: UnwrapOptions,
    options: IonosphereOptions,
    unwrap: Callable,
) -> Path:
    """Make D continuous at `options.d_looks` looks (see `options.d_method`).

    Parameters
    ----------
    prepared : dict[str, Path]
        Outputs from pair preparation. The donor raster is rewritten so donors are
        exactly the pixels where the upsampled D is finite.
    folder : Path
        Working directory for the coarse rasters and the fine result.
    unwrap_options : dolphin.workflows.config.UnwrapOptions
        Configuration of the D unwrap.
    options : IonosphereOptions
        Looks, donor fraction, and intermediate-file settings.
    unwrap : Callable
        The dolphin unwrapper.

    Returns
    -------
    Path
        Unwrapped D in radians on the fine grid.

    """
    looks = options.d_looks
    fine = Grid.from_file(prepared["D_ifg"])
    coarse = coarse_grid(fine, looks)
    donor = io.load_gdal(prepared["donor"]) == 1
    inside = io.load_gdal(prepared["inside"]) == 1
    ifg, cor, sim, coarse_donor, coarse_inside = reduce_pair_d(
        io.load_gdal(prepared["D_ifg"]),
        donor,
        io.load_gdal(prepared["D_cor"]),
        io.load_gdal(prepared["D_sim"]),
        inside,
        looks,
        options.d_looks_min_fraction,
    )

    def write(path: Path, array: np.ndarray, grid: Grid, nodata: float | None) -> Path:
        io.write_arr(
            arr=array,
            output_name=path,
            geotransform=grid.transform.to_gdal(),
            projection=grid.crs.to_wkt(),
            dtype=array.dtype,
            nbands=1,
            nodata=nodata,
            options=WORKING_TIFF_OPTIONS,
        )
        return path

    coarse_phase = None
    if options.d_method == "wrapped":
        coarse_phase = filter_wrapped(
            ifg, coarse_donor, coarse_inside, options.d_wrapped_sigma_px
        )
        path = "wrapped"
    elif options.d_method == "auto":
        coarse_phase, path = auto_wrapped(
            ifg,
            coarse_donor,
            coarse_inside,
            options.d_wrapped_sigma_px,
            options.d_wrapped_max_cycles,
            min_steps=options.d_wrapped_min_step_pixels,
        )
        if path != "wrapped":
            logger.info("%s: wrapped D not safe, using %s", folder.parent.name, path)
    else:
        path = "unwrap"
    (folder.parent / "D_path.txt").write_text(path + "\n")
    if coarse_phase is not None and not options.d_wrapped_smooth:
        coarse_phase = unwrap_about(ifg, coarse_donor, coarse_phase)
    if coarse_phase is not None:
        write(folder / "D_coarse.wrapped.tif", coarse_phase, coarse, np.nan)
        return _write_fine(
            coarse_phase,
            coarse_inside,
            coarse,
            fine,
            donor,
            inside,
            prepared,
            folder,
            write,
        )

    coarse_unw_path, _ = unwrap(
        ifg_filename=write(folder / "D_coarse_ifg.tif", ifg, coarse, 0),
        corr_filename=write(folder / "D_coarse_cor.tif", cor, coarse, None),
        unw_filename=folder / "D_coarse.unw.tif",
        nlooks=options.nlooks * looks * looks,
        mask_filename=write(
            folder / "inside_coarse.tif",
            coarse_inside.astype(np.uint8),
            coarse,
            None,
        ),
        similarity_filename=write(folder / "D_coarse_sim.tif", sim, coarse, None),
        unwrap_options=unwrap_options,
        unw_nodata=np.nan,
        ccl_nodata=0,
        scratchdir=folder / "scratch",
        delete_scratch=not options.keep_intermediates,
    )
    return _write_fine(
        io.load_gdal(coarse_unw_path, masked=True).astype(np.float32).filled(np.nan),
        coarse_inside,
        coarse,
        fine,
        donor,
        inside,
        prepared,
        folder,
        write,
    )


def _write_fine(
    coarse_phase: np.ndarray,
    coarse_inside: np.ndarray,
    coarse: Grid,
    fine: Grid,
    donor: np.ndarray,
    inside: np.ndarray,
    prepared: dict[str, Path],
    folder: Path,
    write: Callable,
) -> Path:
    """Upsample the coarse D, restrict the donors to it, and write D.unw.tif."""
    fine_unw = upsample_unwrapped(coarse_phase, coarse_inside, coarse, fine)
    finite = np.isfinite(fine_unw)
    write(prepared["donor"], (donor & finite).astype(np.uint8), fine, None)
    return write(
        folder / "D.unw.tif",
        np.where(inside & finite, fine_unw, np.nan).astype(np.float32),
        fine,
        np.nan,
    )
