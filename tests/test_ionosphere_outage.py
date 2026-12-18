"""Areas where one acquisition decorrelates while the rest of the stack does not."""

from datetime import datetime

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS

from disp_nisar.ionosphere._main_diff_io import Grid
from disp_nisar.ionosphere.outage import (
    coarse_correlation,
    epoch_outage,
    read_correlation,
    to_grid,
)

D = [datetime(2026, 1, 1 + 6 * k) for k in range(4)]
CRS_ = CRS.from_epsg(32611)


def _stack(bad_date, region, shape=(20, 30)):
    high, low = np.full(shape, 0.9), np.full(shape, 0.9)
    low[region] = 0.1
    pairs = [(D[i], D[j]) for i in range(4) for j in range(i + 1, 4)]
    return {p: (low if bad_date in p else high) for p in pairs}


def test_outage_is_found_where_only_one_acquisitions_pairs_decorrelate():
    region = (slice(5, 12), slice(10, 20))
    out = epoch_outage(_stack(D[1], region), 0.6, 0.5)

    assert set(out) == {D[1]}
    expected = np.zeros((20, 30), bool)
    expected[region] = True
    np.testing.assert_array_equal(out[D[1]], expected)


def test_an_area_incoherent_in_every_pair_is_not_an_outage():
    pairs = [(D[i], D[j]) for i in range(4) for j in range(i + 1, 4)]
    correlations = {p: np.full((5, 5), 0.1) for p in pairs}

    assert epoch_outage(correlations, 0.6, 0.5) == {}


def test_end_acquisitions_are_compared_with_the_pairs_that_do_not_contain_them():
    region = (slice(0, 5), slice(0, 5))
    out = epoch_outage(_stack(D[0], region), 0.6, 0.5)

    assert set(out) == {D[0]}
    assert out[D[0]][region].all()
    assert out[D[0]].sum() == 25


def _write(path, array, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
        crs=CRS_,
        transform=transform,
    ) as dst:
        dst.write(array, 1)
    return path


def test_coarse_correlation_averages_blocks_and_treats_nan_as_zero(tmp_path):
    cor = np.full((20, 20), 0.8, np.float32)
    cor[:10, :10] = np.nan
    path = _write(tmp_path / "c.tif", cor, Affine(10, 0, 0, 0, -10, 200))
    grid = Grid(2, 2, CRS_, Affine(100, 0, 0, 0, -100, 200))

    out = coarse_correlation(*read_correlation(path), grid, 1e-6)

    np.testing.assert_allclose(out, [[0.0, 0.8], [0.8, 0.8]], atol=1e-6)


def test_to_grid_upsamples_by_nearest_and_is_false_outside():
    source = Grid(2, 2, CRS_, Affine(100, 0, 0, 0, -100, 200))
    target = Grid(4, 6, CRS_, Affine(50, 0, 0, 0, -50, 200))

    out = to_grid(np.array([[True, False], [False, False]]), source, target)

    assert out[:2, :2].all()
    assert out.sum() == 4
    assert not out[:, 4:].any()
