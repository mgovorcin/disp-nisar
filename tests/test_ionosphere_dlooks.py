"""Coarse unwrapping of the double difference."""

import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS
from scipy import ndimage

from disp_nisar.ionosphere._main_diff_io import Grid
from disp_nisar.ionosphere.dlooks import (
    auto_wrapped,
    coarse_grid,
    estimate_ramp,
    filter_wrapped,
    phasor_coherence,
    reduce_pair_d,
    unwrap_about,
    upsample_unwrapped,
    wrapped_is_safe,
)

FINE = Grid(40, 48, CRS.from_epsg(32610), Affine(40, 0, 500000, 0, -40, 4000000))


def test_coarse_grid_keeps_the_origin_and_rounds_up():
    coarse = coarse_grid(Grid(41, 48, FINE.crs, FINE.transform), 4)
    assert (coarse.height, coarse.width) == (11, 12)
    assert coarse.transform * (0, 0) == FINE.transform * (0, 0)
    assert coarse.transform.a == 160


def _prepared(donor):
    rows, cols = np.mgrid[: donor.shape[0], : donor.shape[1]]
    phase = 0.01 * cols + 0.02 * rows
    # Placeholders exactly as pair preparation writes them
    z = np.where(donor, np.exp(1j * phase), 1 + 0j).astype(np.complex64)
    cor = np.full(donor.shape, 0.8, np.float32)
    sim = np.full(donor.shape, 0.7, np.float32)
    return phase, z, cor, sim


def test_reduction_ignores_placeholders_and_thresholds_donors():
    donor = np.ones((40, 48), bool)
    donor[:, :8] = False  # two coarse columns with no donors
    donor[::2, 8:12] = False  # one coarse column with half donors
    phase, z, cor, sim = _prepared(donor)

    ifg, coarse_cor, coarse_sim, coarse_donor, _ = reduce_pair_d(
        z, donor, cor, sim, np.ones(donor.shape, bool), 4, min_fraction=0.6
    )

    assert ifg.shape == (10, 12)
    assert not coarse_donor[:, :3].any()
    assert coarse_donor[:, 3:].all()
    assert np.all(ifg[:, :2] == 1 + 0j)
    # The mean phase of the donors, not pulled toward zero by placeholders
    expected = np.angle(np.exp(1j * phase[:4, 12:16]).mean())
    assert np.angle(ifg[0, 3]) == pytest.approx(expected, abs=1e-5)
    assert np.all(coarse_cor[coarse_donor] > 0)
    assert np.all(coarse_cor[~coarse_donor] == 0)
    np.testing.assert_allclose(coarse_sim[coarse_donor], 0.7)


def test_partial_edge_blocks_use_only_their_pixels():
    donor = np.ones((42, 49), bool)
    _, z, cor, sim = _prepared(donor)

    ifg, _, _, coarse_donor, inside = reduce_pair_d(
        z, donor, cor, sim, donor, 4, min_fraction=0.2
    )

    assert ifg.shape == (11, 13)
    assert inside.all()
    # 2 of the 16 pixels is below the 20 % floor, 8 is above it
    assert not coarse_donor[-1, -1]
    assert coarse_donor[-1, 0]
    assert np.isfinite(ifg).all()


def test_block_outside_the_footprint_is_zero():
    donor = np.zeros((40, 48), bool)
    _, z, cor, sim = _prepared(donor)
    ifg, *_ = reduce_pair_d(z, donor, cor, sim, donor, 4, min_fraction=0.1)
    assert np.all(ifg == 0)


def test_upsampling_round_trips_a_smooth_field():
    coarse = coarse_grid(FINE, 4)
    rows, cols = np.mgrid[:10, :12]
    unw = (0.5 * cols + 0.2 * rows).astype(np.float32)

    fine = upsample_unwrapped(unw, np.ones(unw.shape, bool), coarse, FINE)

    rows, cols = np.mgrid[:40, :48]
    truth = 0.5 * ((cols + 0.5) / 4 - 0.5) + 0.2 * ((rows + 0.5) / 4 - 0.5)
    interior = (slice(4, 32), slice(4, 40))
    assert np.abs(fine - truth)[interior].max() < 0.05


def test_upsampling_fills_small_gaps_only():
    coarse = coarse_grid(FINE, 4)
    unw = np.ones((10, 12), np.float32)
    unw[:, :6] = np.nan
    inside = np.ones(unw.shape, bool)

    fine = upsample_unwrapped(unw, inside, coarse, FINE, max_fill_px=2)

    assert np.isnan(fine[:, :8]).all()  # beyond the limit nothing is invented
    assert np.isfinite(fine[:, 20:]).all()


def test_upsampling_stops_without_any_phase():
    unw = np.full((10, 12), np.nan, np.float32)
    with pytest.raises(ValueError, match="no finite phase"):
        upsample_unwrapped(unw, np.ones(unw.shape, bool), coarse_grid(FINE, 4), FINE)


def test_wrapped_filter_keeps_a_smooth_phase_continuous_across_pi():
    rows, cols = np.mgrid[:30, :40]
    truth = np.pi + 0.02 * cols - 0.01 * rows  # straddles the +-pi cut
    donor = np.ones(truth.shape, bool)
    out = filter_wrapped(np.exp(1j * truth), donor, donor, 1.0)
    interior = (slice(5, -5), slice(5, -5))
    offset = np.median(out - truth)
    assert abs(offset - 2 * np.pi * np.round(offset / (2 * np.pi))) < 1e-6
    np.testing.assert_allclose((out - offset)[interior], truth[interior], atol=0.01)


def test_wrapped_filter_reduces_noise_and_fills_gaps():
    rng = np.random.default_rng(0)
    truth = np.full((40, 40), 0.3)
    noisy = truth + rng.normal(0, 0.8, truth.shape)
    donor = np.ones(truth.shape, bool)
    donor[15:20, 15:20] = False
    out = filter_wrapped(np.exp(1j * noisy), donor, np.ones(truth.shape, bool), 3.0)
    assert np.isfinite(out[15:20, 15:20]).all()
    assert np.abs(out - truth)[8:-8, 8:-8].max() < 0.3


def test_wrapped_filter_stays_inside_the_footprint():
    donor = np.ones((20, 20), bool)
    inside = donor.copy()
    inside[:, :5] = False
    out = filter_wrapped(np.ones((20, 20), np.complex64), donor, inside, 1.0)
    assert np.isnan(out[:, :5]).all()
    assert np.isfinite(out[:, 5:]).all()


def test_wrapped_filter_stops_without_donors():
    z = np.ones((10, 10), np.complex64)
    with pytest.raises(ValueError, match="no donor"):
        filter_wrapped(z, np.zeros(z.shape, bool), np.ones(z.shape, bool), 1.0)


def _ramp(cycles, shape=(40, 50)):
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    return 2 * np.pi * cycles * (0.6 * cols / shape[1] + 0.4 * rows / shape[0])


def test_auto_keeps_a_small_signal_wrapped():
    truth = _ramp(0.3) + 1.0
    donor = np.ones(truth.shape, bool)
    phase, path = auto_wrapped(np.exp(1j * truth), donor, donor, 1.0, 0.35)
    assert path == "wrapped"
    interior = (slice(5, -5), slice(5, -5))
    offset = np.median(phase - truth)
    np.testing.assert_allclose((phase - offset)[interior], truth[interior], atol=0.02)


def test_auto_removes_a_ramp_larger_than_half_a_cycle():
    truth = _ramp(1.5)
    donor = np.ones(truth.shape, bool)
    plain = filter_wrapped(np.exp(1j * truth), donor, donor, 1.0)
    assert not wrapped_is_safe(plain, donor, 0.35)
    phase, path = auto_wrapped(np.exp(1j * truth), donor, donor, 1.0, 0.35)
    assert path == "wrapped_ramp"
    interior = (slice(5, -5), slice(5, -5))
    offset = np.median(phase - truth)
    np.testing.assert_allclose((phase - offset)[interior], truth[interior], atol=0.02)


def test_auto_gives_up_on_a_large_curved_signal():
    rows, cols = np.mgrid[:40, :50]
    truth = 2 * np.pi * 1.5 * (((cols - 25) / 25.0) ** 2 + ((rows - 20) / 20.0) ** 2)
    donor = np.ones(truth.shape, bool)
    phase, path = auto_wrapped(np.exp(1j * truth), donor, donor, 1.0, 0.35)
    assert path == "unwrap"
    assert phase is None


def test_ramp_estimate_leaves_a_small_residual_through_noise():
    rng = np.random.default_rng(1)
    truth = _ramp(2.0)
    z = np.exp(1j * (truth + rng.normal(0, 0.5, truth.shape)))
    ramp = estimate_ramp(z, np.ones(truth.shape, bool))
    residual = (truth - truth[0, 0]) - (ramp - ramp[0, 0])
    assert np.ptp(residual) < 2 * np.pi * 0.1


def test_phasor_coherence_is_high_on_a_smooth_phase_and_low_on_noise():
    rng = np.random.default_rng(1)
    phase = _ramp(0.3, shape=(60, 60))
    phase[20:40, 20:40] = rng.uniform(-np.pi, np.pi, (20, 20))
    donor = np.ones(phase.shape, bool)
    coherence = phasor_coherence(np.exp(1j * phase), donor, 1.0)
    assert coherence[5:15, 5:15].min() > 0.95
    assert np.median(coherence[25:35, 25:35]) < 0.4


def test_auto_keeps_a_small_signal_wrapped_despite_a_pocket_of_noise():
    rows, cols = np.mgrid[:80, :100]
    truth = 2 * np.pi * 0.3 * cols / 100 + 1.0
    ifg = np.exp(1j * truth)
    rng = np.random.default_rng(0)
    ifg[40:46, 50:56] = np.exp(1j * rng.uniform(-np.pi, np.pi, (6, 6)))
    donor = np.ones(truth.shape, bool)
    assert not wrapped_is_safe(filter_wrapped(ifg, donor, donor, 1.0), donor, 0.35)
    _, path = auto_wrapped(ifg, donor, donor, 1.0, 0.35)
    assert path == "wrapped"


def test_auto_gives_up_on_a_coherent_local_wrap():
    rows, cols = np.mgrid[:80, :100]
    bump = 2 * np.pi * np.exp(-((rows - 40) ** 2 + (cols - 50) ** 2) / (2 * 3.0**2))
    truth = 2 * np.pi * 0.3 * cols / 100 + bump
    donor = np.ones(truth.shape, bool)
    phase = filter_wrapped(np.exp(1j * truth), donor, donor, 1.0)
    assert wrapped_is_safe(phase, donor, 0.35, np.zeros(truth.shape, bool))
    _, path = auto_wrapped(np.exp(1j * truth), donor, donor, 1.0, 0.35)
    assert path == "unwrap"


def test_wrapped_is_safe_counts_steps_against_min_steps():
    phase = np.zeros((20, 20))
    phase[5, 5:8] = 3.0
    donor = np.ones(phase.shape, bool)
    # 3 pixels, each stepping to its 4 neighbours except along the row: 8 steps
    assert not wrapped_is_safe(phase, donor, 0.49, min_steps=1)
    assert not wrapped_is_safe(phase, donor, 0.49, min_steps=8)
    assert wrapped_is_safe(phase, donor, 0.49, min_steps=9)


def test_auto_keeps_wrapped_despite_a_short_edge_strip_half_a_cycle_off():
    rows, cols = np.mgrid[:80, :100]
    strip = (cols >= 60) & (cols < 62) & (rows >= 40) & (rows < 45)
    donor = (cols < 60) | strip
    truth = 2 * np.pi * 0.1 * cols / 100 + np.where(strip, 2 * np.pi * 0.45, 0)
    ifg = np.where(donor, np.exp(1j * truth), 0)
    assert auto_wrapped(ifg, donor, donor, 1.0, 0.35, min_steps=1)[1] == "unwrap"
    assert auto_wrapped(ifg, donor, donor, 1.0, 0.35)[1] == "wrapped"


def test_auto_ignores_steps_in_a_corridor_fed_by_a_few_scattered_donors():
    rows, cols = np.mgrid[:120, :100]
    rng = np.random.default_rng(3)
    corridor = (rows >= 90) & (cols > 40) & (cols < 60)
    scattered = corridor & (rng.random(rows.shape) < 0.05)
    truth = np.where(
        scattered, rng.uniform(-np.pi, np.pi, rows.shape), 2 * np.pi * 0.1 * cols / 100
    )
    donor = (rows < 80) | scattered
    inside = np.ones(rows.shape, bool)
    ifg = np.where(donor, np.exp(1j * truth), 0)
    assert auto_wrapped(ifg, donor, inside, 1.0, 0.35, min_density=0.0)[1] == "unwrap"
    assert auto_wrapped(ifg, donor, inside, 1.0, 0.35)[1] == "wrapped"


def test_unwrap_about_keeps_donor_noise_and_the_reference_cycle():
    rng = np.random.default_rng(1)
    rows, cols = np.mgrid[:30, :40]
    truth = np.pi + 0.05 * cols  # crosses the +-pi cut
    noisy = truth + rng.normal(0, 0.5, truth.shape)
    donor = np.ones(truth.shape, bool)
    donor[10:15, 10:15] = False
    ifg = np.exp(1j * noisy)
    out = unwrap_about(
        ifg, donor, filter_wrapped(ifg, donor, np.ones(truth.shape, bool), 2.0)
    )
    assert np.isnan(out[10:15, 10:15]).all()
    shift = np.round(np.nanmedian(out - noisy) / (2 * np.pi)) * 2 * np.pi
    np.testing.assert_allclose((out - shift)[donor], noisy[donor], atol=1e-5)


def test_unwrap_about_is_nan_where_the_reference_is():
    ifg = np.exp(1j * np.full((5, 5), 0.4))
    ref = np.zeros((5, 5))
    ref[0] = np.nan
    out = unwrap_about(ifg, np.ones((5, 5), bool), ref)
    assert np.isnan(out[0]).all()
    np.testing.assert_allclose(out[1:], 0.4, atol=1e-6)


def test_wrapped_filter_treats_beyond_the_edge_as_no_data():
    phase = np.zeros((20, 20))
    phase[:, -1] = 1.0
    donor = np.ones(phase.shape, bool)
    out = filter_wrapped(np.exp(1j * phase), donor, donor, 2.0)
    pad = 12
    unit = np.pad(np.exp(1j * phase), pad)
    weight = np.pad(donor.astype(float), pad)
    smooth = ndimage.gaussian_filter(unit.real, 2.0) + 1j * ndimage.gaussian_filter(
        unit.imag, 2.0
    )
    expected = np.angle(smooth)[pad:-pad, pad:-pad]
    assert (ndimage.gaussian_filter(weight, 2.0)[pad:-pad, pad:-pad] > 0).all()
    np.testing.assert_allclose(out, expected, atol=1e-5)
