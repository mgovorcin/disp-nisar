"""Areas where a single acquisition decorrelates while the rest of the stack does not.

An acquisition can lose coherence over part of the frame (interference, a wet
surface, a processing fault) while the acquisitions around it stay coherent there.
Every pair that contains it then carries a few pixels that still pass the per-pixel
correlation threshold but whose phase is unrelated to the ionosphere. The test here
is regional: each pair's correlation is averaged onto a coarse grid and smoothed,
and an acquisition is out where the pairs that contain it are much less coherent
than the pairs that do not.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

from ._main_diff_io import Grid

logger = logging.getLogger(__name__)


def read_correlation(path: Path) -> tuple[np.ndarray, Affine, CRS]:
    """Read a correlation raster with non-finite values set to 0.

    Parameters
    ----------
    path : Path
        Correlation raster.

    Returns
    -------
    tuple[np.ndarray, Affine, CRS]
        Correlation, transform and CRS.

    """
    with rasterio.open(path) as src:
        data = np.nan_to_num(src.read(1).astype(np.float32), nan=0.0)
        return data, src.transform, src.crs


def coarse_correlation(
    data: np.ndarray, transform: Affine, crs: CRS, grid: Grid, sigma_px: float
) -> np.ndarray:
    """Average a correlation array onto `grid` and smooth it.

    Not thread-safe: `rasterio.warp.reproject` on arrays is called here.

    Parameters
    ----------
    data : np.ndarray
        Correlation on its own grid, from `read_correlation`.
    transform : Affine
        Transform of `data`.
    crs : CRS
        CRS of `data`.
    grid : Grid
        Coarse target grid.
    sigma_px : float
        Gaussian standard deviation in target pixels.

    Returns
    -------
    np.ndarray
        Smoothed correlation on `grid`.

    """
    out = np.zeros((grid.height, grid.width), np.float32)
    reproject(
        data,
        out,
        src_transform=transform,
        src_crs=crs,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        resampling=Resampling.average,
        init_dest_nodata=False,
    )
    return ndimage.gaussian_filter(out, sigma_px)


def epoch_outage(
    correlations: Mapping[tuple[datetime, datetime], np.ndarray],
    min_correlation: float,
    ratio: float,
) -> dict[datetime, np.ndarray]:
    """Find, per acquisition, where its pairs decorrelate but the others do not.

    Parameters
    ----------
    correlations : Mapping[tuple[datetime, datetime], np.ndarray]
        Smoothed correlation of each pair, all on one grid.
    min_correlation : float
        The other pairs must reach this median correlation for a pixel to count.
    ratio : float
        A pixel is out when the median correlation of the acquisition's pairs is
        below `ratio` times that of the other pairs.

    Returns
    -------
    dict[datetime, np.ndarray]
        Boolean outage mask of every acquisition that has one.

    Notes
    -----
    The other pairs are those that span the acquisition without containing it;
    an acquisition at either end of the stack, which no pair spans, is compared
    with all pairs that do not contain it.

    """
    dates = sorted({d for pair in correlations for d in pair})
    out = {}
    for date in dates:
        own = [c for pair, c in correlations.items() if date in pair]
        others = [
            c for pair, c in correlations.items() if pair[0] < date < pair[1]
        ] or [c for pair, c in correlations.items() if date not in pair]
        if not own or not others:
            continue
        own_median = np.median(np.stack(own), axis=0)
        other_median = np.median(np.stack(others), axis=0)
        mask = (other_median >= min_correlation) & (own_median < ratio * other_median)
        if mask.any():
            out[date] = mask
    return out


def to_grid(mask: np.ndarray, source: Grid, grid: Grid) -> np.ndarray:
    """Resample a boolean mask onto `grid` by nearest neighbor; outside is False."""
    out = np.zeros((grid.height, grid.width), np.uint8)
    reproject(
        mask.astype(np.uint8),
        out,
        src_transform=source.transform,
        src_crs=source.crs,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        resampling=Resampling.nearest,
        init_dest_nodata=False,
    )
    return out.astype(bool)
