"""Run main_diff end to end on a synthetic stack with a known ionosphere.

The answer is an observation rather than a recording: the phases are built from a
chosen ionosphere and non-dispersive signal, so the correction must return that
ionosphere. Only the unwrapper is replaced, since these phases do not wrap.
"""

import shutil
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pytest
import rasterio
from affine import Affine
from dolphin.workflows.config import UnwrapOptions
from rasterio.crs import CRS

from disp_nisar.ionosphere._main_diff_io import Grid
from disp_nisar.ionosphere.ionosphere_filter import apply_ionosphere_filter
from disp_nisar.ionosphere.main_diff import (
    BandInputs,
    _process_pairs,
    estimate_iono_main_diff,
    run_main_diff_estimation,
)
from disp_nisar.ionosphere.options import IonosphereFilterOptions, IonosphereOptions
from disp_nisar.ionosphere.utils import freq_to_wavelength

F_A, F_B = 1.2395e9, 1.2935e9
CRS_ = CRS.from_epsg(32611)
X0, Y0 = 500000.0, 3800000.0
# The real ratio on NISAR 20+5 frames is non-integer (30 m to 40 m)
SHAPE_A, TRANSFORM_A = (120, 160), Affine(30, 0, X0, 0, -30, Y0)
SHAPE_B, TRANSFORM_B = (90, 120), Affine(40, 0, X0, 0, -40, Y0)
DATES = ["20260101", "20260113", "20260125"]
PAIRS = [(0, 1), (1, 2), (0, 2)]
REFERENCE_A = (60, 80)
# Ionosphere at each epoch, as radians per frame width along x and y
IONO_RAMPS = [(0.0, 0.0), (0.6, -0.3), (-0.4, 0.5)]
OFFSETS = [0.0, 0.3, -0.4]
WIDTH_M = 4800.0


def _xy(shape, transform):
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    x, y = transform * (cols + 0.5, rows + 0.5)
    return x - X0, y - Y0


def _iono(epoch, x, y):
    gx, gy = IONO_RAMPS[epoch]
    return (gx * x + gy * y) / WIDTH_M


def _write(path, array, transform, nodata=None):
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
        nodata=nodata,
    ) as dst:
        dst.write(array, 1)
    return path


def _band_inputs(folder, shape, transform, phase_of_pair):
    folder.mkdir()
    ifgs, cors = [], []
    for i, j in PAIRS:
        name = f"{DATES[i]}_{DATES[j]}"
        phase = phase_of_pair(i, j, *_xy(shape, transform))
        ifgs.append(
            _write(
                folder / f"{name}.int.tif",
                np.exp(1j * phase).astype(np.complex64),
                transform,
            )
        )
        cors.append(
            _write(folder / f"{name}.cor.tif", np.full(shape, 0.9, "f4"), transform)
        )
    similarity = _write(folder / "similarity.tif", np.full(shape, 0.9, "f4"), transform)
    return BandInputs(ifgs, cors, similarity)


def _write_gslc(path):
    with h5py.File(path, "w") as f:
        for band, shape, step in (("A", SHAPE_A, 30.0), ("B", SHAPE_B, 40.0)):
            group = f.create_group(f"science/LSAR/GSLC/grids/frequency{band}")
            group["mask"] = np.ones(shape, np.uint8)
            group["xCoordinates"] = X0 + step / 2 + step * np.arange(shape[1])
            group["yCoordinates"] = Y0 - step / 2 - step * np.arange(shape[0])
            group["xCoordinateSpacing"] = step
            group["yCoordinateSpacing"] = -step
            group["projection"] = 32611
    return path


@pytest.fixture
def unwrap_calls(monkeypatch):
    """Replace the unwrapper with the wrapped phase, which never wraps here."""
    calls = []

    def fake_unwrap(*, ifg_filename, unw_filename, **_kwargs):
        calls.append(ifg_filename)
        with rasterio.open(ifg_filename) as ds:
            phase = np.angle(ds.read(1)).astype(np.float32)
            profile = ds.profile
        profile.update(dtype="float32", nodata=np.nan)
        with rasterio.open(unw_filename, "w", **profile) as dst:
            dst.write(phase, 1)
        return unw_filename, None

    monkeypatch.setattr("dolphin.unwrap.unwrap", fake_unwrap)
    return calls


@pytest.fixture
def stack(tmp_path):
    def phase_a(i, j, x, y):
        return OFFSETS[j] - OFFSETS[i] + _iono(j, x, y) - _iono(i, x, y)

    def phase_b(i, j, x, y):
        nondispersive = (OFFSETS[j] - OFFSETS[i]) * F_B / F_A
        return nondispersive + (_iono(j, x, y) - _iono(i, x, y)) * F_A / F_B

    products = [
        _write(
            tmp_path / f"{DATES[0]}_{DATES[k]}.tif",
            np.zeros(SHAPE_A, "f4"),
            TRANSFORM_A,
            nodata=np.nan,
        )
        for k in (1, 2)
    ]
    return {
        "band_a": _band_inputs(tmp_path / "A", SHAPE_A, TRANSFORM_A, phase_a),
        "band_b": _band_inputs(tmp_path / "B", SHAPE_B, TRANSFORM_B, phase_b),
        "gslc_by_date": {
            datetime.strptime(d, "%Y%m%d"): _write_gslc(
                tmp_path / f"NISAR_L2_GSLC_{d}.h5"
            )
            for d in DATES
        },
        "output_timeseries_paths": products,
        "reference_a": REFERENCE_A,
        "f_A": F_A,
        "f_B": F_B,
        "out_dir": tmp_path / "iono",
        "unwrap_options": UnwrapOptions(unwrap_method="snaphu"),
    }


def _options(**kwargs):
    kwargs.setdefault("d_method", "unwrap")
    kwargs.setdefault(
        "filtering",
        IonosphereFilterOptions(sigma_m=(120.0, 120.0), donor_erosion_px=(0, 0)),
    )
    return IonosphereOptions(method="main_diff", **kwargs)


def _read(path):
    with rasterio.open(path) as ds:
        return ds.read(1)


def test_estimator_recovers_the_ionosphere():
    rng = np.random.default_rng(0)
    nondispersive, iono = rng.normal(size=(2, 4, 5))
    phase_a = nondispersive + iono
    phase_b = nondispersive * F_B / F_A + iono * F_A / F_B
    out = estimate_iono_main_diff(F_A, F_B, phase_a, phase_a - phase_b)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, iono, atol=1e-5)


@pytest.mark.parametrize(
    ("f_a", "f_b", "message"),
    [
        (F_A, F_A, "indistinguishable"),
        (-F_A, F_B, "finite and positive"),
        (F_A, np.nan, "finite and positive"),
    ],
)
def test_estimator_rejects_bad_frequencies(f_a, f_b, message):
    with pytest.raises(ValueError, match=message):
        estimate_iono_main_diff(f_a, f_b, np.zeros((1, 1)), np.zeros((1, 1)))


def test_estimator_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shapes differ"):
        estimate_iono_main_diff(F_A, F_B, np.zeros((1, 1)), np.zeros((1, 2)))


@pytest.mark.parametrize("product", [0, 1])
def test_correction_returns_the_known_ionosphere(stack, unwrap_calls, product):
    outputs = run_main_diff_estimation(**stack, options=_options())

    assert [p.name for p in outputs] == [
        "20260101_20260113_iono.tif",
        "20260101_20260125_iono.tif",
    ]
    assert len(unwrap_calls) == 2 * len(PAIRS)
    with rasterio.open(outputs[product]) as ds:
        assert ds.units == ("meters",)
        assert ds.tags()["ionosphere_method"] == "main_diff"
        correction = ds.read(1)
    assert correction.shape == SHAPE_A
    assert correction[REFERENCE_A] == pytest.approx(0.0, abs=1e-6)

    x, y = _xy(SHAPE_A, TRANSFORM_A)
    epoch = product + 1
    iono = _iono(epoch, x, y)
    expected = -freq_to_wavelength(F_A) / (4 * np.pi) * (iono - iono[REFERENCE_A])
    interior = (slice(25, -25), slice(25, -25))
    # 1 mm, against a signal of about 10 mm across the interior
    assert np.ptp(expected[interior]) > 0.005
    np.testing.assert_allclose(correction[interior], expected[interior], atol=1e-3)


@pytest.mark.usefixtures("unwrap_calls")
def test_a_keeps_its_support_where_only_b_is_lost(stack):
    name = f"{DATES[0]}_{DATES[1]}"
    lost_on_b = (slice(10, 30), slice(10, 30))
    cor_b = np.full(SHAPE_B, 0.9, "f4")
    cor_b[lost_on_b] = 0.0
    _write(stack["out_dir"].parent / "B" / f"{name}.cor.tif", cor_b, TRANSFORM_B)

    run_main_diff_estimation(**stack, options=_options(keep_intermediates=True))

    pair = stack["out_dir"] / "pairs" / name
    interior = (slice(15, 25), slice(15, 25))
    assert (_read(pair / "A_cor.tif")[interior] > 0).all()
    # A carries its own phase there, not the unit placeholder
    assert (np.angle(_read(pair / "A_ifg.tif")[interior]) != 0).any()
    assert (_read(pair / "D_cor.tif")[interior] == 0).all()
    assert (_read(pair / "donor.tif")[interior] == 0).all()


def test_native_d_gives_the_same_correction_on_a_smooth_ionosphere(stack, unwrap_calls):
    coarse = run_main_diff_estimation(**stack, options=_options(d_looks=10))
    expected = _read(coarse[0])
    assert any("D_coarse_ifg" in str(call) for call in unwrap_calls)
    unwrap_calls.clear()

    native = run_main_diff_estimation(
        **stack, options=_options(d_looks=1, resume=False)
    )

    assert not any("D_coarse_ifg" in str(call) for call in unwrap_calls)
    interior = (slice(25, -25), slice(25, -25))
    np.testing.assert_allclose(
        _read(native[0])[interior], expected[interior], atol=1e-3
    )


def test_wrapped_d_skips_the_d_unwrap_and_gives_the_same_correction(
    stack, unwrap_calls
):
    unwrapped = run_main_diff_estimation(**stack, options=_options(d_looks=10))
    expected = _read(unwrapped[0])
    unwrap_calls.clear()

    wrapped = run_main_diff_estimation(
        **stack, options=_options(d_looks=10, d_method="wrapped", resume=False)
    )

    assert len(unwrap_calls) == len(PAIRS)
    assert not any("D_" in Path(str(call)).name for call in unwrap_calls)
    interior = (slice(25, -25), slice(25, -25))
    np.testing.assert_allclose(
        _read(wrapped[0])[interior], expected[interior], atol=2e-3
    )


def test_auto_d_takes_the_wrapped_path_on_a_smooth_ionosphere(stack, unwrap_calls):
    out = run_main_diff_estimation(
        **stack, options=_options(d_looks=10, d_method="auto")
    )

    assert len(unwrap_calls) == len(PAIRS)
    paths = sorted(Path(stack["out_dir"]).glob("pairs/*/D_path.txt"))
    assert len(paths) == len(PAIRS)
    assert {p.read_text().strip() for p in paths} == {"wrapped"}
    assert np.isfinite(_read(out[0])).any()


def test_changing_d_looks_stops_a_resume(stack, unwrap_calls):
    run_main_diff_estimation(**stack, options=_options(d_looks=10))
    count = len(unwrap_calls)
    with pytest.raises(ValueError, match="used different"):
        run_main_diff_estimation(**stack, options=_options(d_looks=4))
    assert len(unwrap_calls) == count


def _robust_options(**kwargs):
    return _options(
        filtering=IonosphereFilterOptions(
            method="robust",
            sigma_m=(120.0, 120.0),
            robust_fallback_sigma_m=500.0,
            robust_clip_block_m=500.0,
            **kwargs,
        )
    )


def _write_incidence(tmp_path):
    x, _ = _xy(SHAPE_B, TRANSFORM_B)
    return _write(
        tmp_path / "incidence.tif", (33.0 + x / 400.0).astype("f4"), TRANSFORM_B
    )


def test_robust_filter_returns_the_known_ionosphere(stack, unwrap_calls, tmp_path):
    outputs = run_main_diff_estimation(
        **stack,
        options=_robust_options(robust_near_range_exclude_km=0.4),
        incidence_file=_write_incidence(tmp_path),
    )

    assert len(unwrap_calls) == 2 * len(PAIRS)
    correction = _read(outputs[1])
    x, y = _xy(SHAPE_A, TRANSFORM_A)
    iono = _iono(2, x, y)
    expected = -freq_to_wavelength(F_A) / (4 * np.pi) * (iono - iono[REFERENCE_A])
    interior = (slice(35, -35), slice(35, -35))
    np.testing.assert_allclose(correction[interior], expected[interior], atol=1e-3)
    band = _read(stack["out_dir"] / "timeseries" / "near_range_band.tif")
    # 400 m is 10 pixels from the near edge, away from the frame's corners
    assert band[45, :10].all()
    assert not band[45, 12:].any()


def test_near_range_band_is_measured_from_the_swath_over_water(
    stack, unwrap_calls, tmp_path
):
    land = np.ones(SHAPE_A, np.uint8)
    land[:, :40] = 0
    outputs = run_main_diff_estimation(
        **stack,
        options=_robust_options(robust_near_range_exclude_km=0.4).model_copy(
            update={"mask_water": True}
        ),
        incidence_file=_write_incidence(tmp_path),
        land_mask_file=_write(tmp_path / "land.tif", land, TRANSFORM_A),
    )

    assert len(unwrap_calls) == 2 * len(PAIRS)
    band = _read(stack["out_dir"] / "timeseries" / "near_range_band.tif")
    # The swath edge is under water; the shore at 1.2 km lies outside the band
    assert not band[45, 30:].any()
    assert np.isfinite(_read(outputs[1])[45, 45:60]).all()


def test_robust_filter_runs_without_an_incidence_layer(stack, unwrap_calls):
    assert not unwrap_calls
    outputs = run_main_diff_estimation(**stack, options=_robust_options())
    assert not (stack["out_dir"] / "timeseries" / "near_range_band.tif").exists()
    assert np.isfinite(_read(outputs[0])).any()


def test_robust_filter_weights_equally_with_too_few_epochs(stack, unwrap_calls):
    assert not unwrap_calls
    run_main_diff_estimation(**stack, options=_robust_options())
    noise = stack["out_dir"] / "timeseries" / "ionosphere_noise.rad.tif"
    assert np.isnan(_read(noise)).all()


def test_noise_weights_can_be_turned_off(stack, unwrap_calls):
    assert not unwrap_calls
    run_main_diff_estimation(
        **stack, options=_robust_options(robust_noise_weights=False)
    )
    assert not (stack["out_dir"] / "timeseries" / "ionosphere_noise.rad.tif").exists()


def test_robust_layers_reach_the_filter(stack, unwrap_calls, tmp_path, monkeypatch):
    seen = []

    def recording_filter(phase, **kwargs):
        seen.append(kwargs)
        return apply_ionosphere_filter(phase, **kwargs)

    monkeypatch.setattr(
        "disp_nisar.ionosphere.main_diff.apply_ionosphere_filter", recording_filter
    )
    run_main_diff_estimation(
        **stack,
        options=_robust_options(robust_near_range_exclude_km=0.4),
        incidence_file=_write_incidence(tmp_path),
    )

    assert len(unwrap_calls) == 2 * len(PAIRS)
    assert len(seen) == 2
    assert seen[0]["noise"].shape == SHAPE_B
    assert seen[0]["exclude_mask"].dtype == bool
    assert seen[0]["exclude_mask"][45, :10].all()


def test_retuning_robust_settings_rebuilds_its_layers(stack, unwrap_calls, tmp_path):
    incidence = _write_incidence(tmp_path)
    run_main_diff_estimation(
        **stack,
        options=_robust_options(robust_near_range_exclude_km=0.4),
        incidence_file=incidence,
    )
    count = len(unwrap_calls)
    band_path = stack["out_dir"] / "timeseries" / "near_range_band.tif"
    narrow = np.count_nonzero(_read(band_path))

    run_main_diff_estimation(
        **stack,
        options=_robust_options(robust_near_range_exclude_km=1.2),
        incidence_file=incidence,
    )

    assert len(unwrap_calls) == count
    assert np.count_nonzero(_read(band_path)) > narrow


@pytest.mark.parametrize("method", ["guided", "robust"])
def test_workers_give_the_same_output(stack, unwrap_calls, method):
    """Pairs are reused here, since the fake unwrapper cannot reach spawned workers."""
    options = _robust_options() if method == "robust" else _options()
    before = [
        _read(path) for path in run_main_diff_estimation(**stack, options=options)
    ]
    count = len(unwrap_calls)
    shutil.rmtree(stack["out_dir"] / "timeseries")
    shutil.rmtree(stack["out_dir"] / "corrections")

    workers = options.model_copy(update={"n_workers": 2})
    after = [_read(path) for path in run_main_diff_estimation(**stack, options=workers)]

    assert len(unwrap_calls) == count
    for first, second in zip(before, after, strict=True):
        np.testing.assert_array_equal(first, second)


def test_changing_workers_does_not_stop_a_resume(stack, unwrap_calls):
    run_main_diff_estimation(**stack, options=_options())
    count = len(unwrap_calls)
    run_main_diff_estimation(**stack, options=_options(n_workers=3))
    assert len(unwrap_calls) == count


@pytest.mark.parametrize("workers", [1, 3])
def test_process_pairs_keeps_input_order(tmp_path, workers):
    tasks = []
    for i in range(5):
        folder = tmp_path / f"pair{i}"
        folder.mkdir()
        for name in ("A.unw.tif", "D.unw.tif", "donor.tif"):
            (folder / name).write_bytes(b"")
        tasks.append(({}, {}, folder))
    grid = Grid.from_file(
        _write(tmp_path / "grid.tif", np.zeros(SHAPE_B, "f4"), TRANSFORM_B)
    )

    jobs = _process_pairs(tasks, grid, None, _options(n_workers=workers))

    assert [job["D_unw"].parent.name for job in jobs] == [f"pair{i}" for i in range(5)]


def test_process_pairs_propagates_a_worker_failure(tmp_path):
    grid = Grid.from_file(
        _write(tmp_path / "grid.tif", np.zeros(SHAPE_B, "f4"), TRANSFORM_B)
    )
    tasks = [({}, {}, tmp_path / f"pair{i}") for i in range(2)]
    with pytest.raises(KeyError, match="ifg_A"):
        _process_pairs(tasks, grid, None, _options(n_workers=2))


def test_resume_reuses_finished_work(stack, unwrap_calls):
    first = run_main_diff_estimation(**stack, options=_options())
    before = _read(first[0])
    count = len(unwrap_calls)

    second = run_main_diff_estimation(**stack, options=_options())

    assert len(unwrap_calls) == count
    np.testing.assert_array_equal(_read(second[0]), before)


def test_retuning_the_filter_does_not_redo_the_unwrapping(stack, unwrap_calls):
    first = run_main_diff_estimation(**stack, options=_options())
    before = _read(first[0])
    count = len(unwrap_calls)

    options = _options(
        filtering=IonosphereFilterOptions(
            method="smooth_iono", sigma_m=(400.0, 400.0), donor_erosion_px=(0, 0)
        )
    )
    second = run_main_diff_estimation(**stack, options=options)

    assert len(unwrap_calls) == count
    assert not np.allclose(_read(second[0]), before, equal_nan=True)


@pytest.mark.parametrize(
    ("change", "changed"),
    [
        ({"options": _options(correlation_threshold=0.5)}, "options"),
        ({"reference_a": (40, 40)}, "reference_a"),
    ],
)
def test_resume_stops_when_settings_changed(stack, unwrap_calls, change, changed):
    """Regression: old pairs were silently reused after a settings change."""
    run_main_diff_estimation(**stack, options=_options())
    count = len(unwrap_calls)

    kwargs = {"options": _options(), **stack, **change}
    with pytest.raises(ValueError, match=rf"used different \['{changed}'\]"):
        run_main_diff_estimation(**kwargs)
    assert len(unwrap_calls) == count


def test_resume_stops_when_an_input_changed(stack, unwrap_calls):
    assert not unwrap_calls
    run_main_diff_estimation(**stack, options=_options())
    similarity = stack["band_b"].similarity
    _write(similarity, np.full(SHAPE_B, 0.8, "f4"), TRANSFORM_B)
    with pytest.raises(ValueError, match=r"used different \['inputs'\]"):
        run_main_diff_estimation(**stack, options=_options())


def test_resume_stops_on_results_without_a_record(stack, unwrap_calls):
    assert not unwrap_calls
    (stack["out_dir"] / "pairs").mkdir(parents=True)
    with pytest.raises(ValueError, match="no settings record"):
        run_main_diff_estimation(**stack, options=_options())


def test_resume_false_discards_old_results(stack, unwrap_calls):
    run_main_diff_estimation(**stack, options=_options())
    count = len(unwrap_calls)

    run_main_diff_estimation(
        **stack, options=_options(correlation_threshold=0.5, resume=False)
    )

    assert len(unwrap_calls) == 2 * count


def test_networks_must_match(stack, unwrap_calls):
    assert not unwrap_calls
    band_b = stack["band_b"]
    stack["band_b"] = BandInputs(
        band_b.interferograms[:-1], band_b.correlations[:-1], band_b.similarity
    )
    with pytest.raises(ValueError, match="networks must match exactly"):
        run_main_diff_estimation(**stack, options=_options())


def _add_compressed_pair(stack):
    """Give A a pair with a compressed reference, which B and the masks lack."""
    band_a = stack["band_a"]
    ifg, cor = band_a.interferograms[0], band_a.correlations[0]
    extra_ifg = ifg.with_name(f"20251201_{DATES[0]}.int.tif")
    extra_cor = cor.with_name(f"20251201_{DATES[0]}.cor.tif")
    extra_ifg.write_bytes(ifg.read_bytes())
    extra_cor.write_bytes(cor.read_bytes())
    stack["band_a"] = BandInputs(
        [*band_a.interferograms, extra_ifg],
        [*band_a.correlations, extra_cor],
        band_a.similarity,
    )


def test_forward_network_matches_the_historical_correction(stack, unwrap_calls):
    historical = _read(run_main_diff_estimation(**stack, options=_options())[0])
    count = len(unwrap_calls)
    _add_compressed_pair(stack)

    forward = run_main_diff_estimation(
        **stack, options=_options(resume=False), strict_network=False
    )

    assert len(unwrap_calls) == 2 * count  # the compressed pair is not unwrapped
    np.testing.assert_array_equal(_read(forward[0]), historical)


def test_historical_run_rejects_a_compressed_pair(stack, unwrap_calls):
    _add_compressed_pair(stack)
    with pytest.raises(ValueError, match="networks must match exactly"):
        run_main_diff_estimation(**stack, options=_options())
    assert not unwrap_calls


def test_bands_must_have_a_correlation_per_ifg(stack, unwrap_calls):
    band_b = stack["band_b"]
    stack["band_b"] = BandInputs(
        band_b.interferograms, band_b.correlations[:-1], band_b.similarity
    )
    with pytest.raises(ValueError, match="networks must match exactly"):
        run_main_diff_estimation(**stack, options=_options(), strict_network=False)
    assert not unwrap_calls


def test_missing_gslc_is_reported(stack, unwrap_calls):
    assert not unwrap_calls
    stack["gslc_by_date"].pop(next(iter(stack["gslc_by_date"])))
    with pytest.raises(ValueError, match="Missing raw GSLC masks"):
        run_main_diff_estimation(**stack, options=_options())


def test_reference_outside_the_product_is_rejected(stack, unwrap_calls):
    assert not unwrap_calls
    stack["reference_a"] = (5000, 0)
    with pytest.raises(ValueError, match="outside A product grid"):
        run_main_diff_estimation(**stack, options=_options())


def test_bands_must_stay_on_one_grid(stack, unwrap_calls):
    assert not unwrap_calls
    similarity = stack["band_b"].similarity
    _write(similarity, np.full((10, 10), 0.9, "f4"), TRANSFORM_B)
    with pytest.raises(ValueError, match="Grid differs from the band"):
        run_main_diff_estimation(**stack, options=_options())


def test_b_grid_must_not_be_finer_than_a(stack, unwrap_calls):
    assert not unwrap_calls
    stack["band_a"], stack["band_b"] = stack["band_b"], stack["band_a"]
    with pytest.raises(ValueError, match="must not be finer"):
        run_main_diff_estimation(**stack, options=_options())


def test_other_unwrappers_are_rejected(stack, unwrap_calls):
    assert not unwrap_calls
    stack["unwrap_options"] = UnwrapOptions(unwrap_method="spurt")
    with pytest.raises(ValueError, match="supports snaphu or whirlwind"):
        run_main_diff_estimation(**stack, options=_options())


def test_a_reference_in_a_gap_stops_the_export(stack, unwrap_calls):
    """No correction can be referenced there, so none may be published."""
    assert not unwrap_calls
    options = _options(
        filtering=IonosphereFilterOptions(
            sigma_m=(120.0, 120.0), donor_erosion_px=(0, 0), restore_mask=True
        ),
    )
    similarity = stack["band_a"].similarity
    values = np.full(SHAPE_A, 0.9, "f4")
    values[50:70, 70:90] = 0.0
    _write(similarity, values, TRANSFORM_A)
    with pytest.raises(ValueError, match="no supported ionosphere estimate"):
        run_main_diff_estimation(**stack, options=options)


def _water_strip(tmp_path):
    """Land mask on the A grid with water over A columns 120-139."""
    land = np.ones(SHAPE_A, np.uint8)
    land[:, 120:140] = 0
    return _write(tmp_path / "land.tif", land, TRANSFORM_A)


@pytest.mark.usefixtures("unwrap_calls")
def test_mask_water_keeps_water_out_of_the_unwrapping(stack, tmp_path):
    outputs = run_main_diff_estimation(
        **stack,
        options=_options(mask_water=True, keep_intermediates=True),
        land_mask_file=_water_strip(tmp_path),
    )

    out_dir = stack["out_dir"]
    pair = out_dir / "pairs" / f"{DATES[0]}_{DATES[1]}"
    # B columns 90-104 lie under the strip
    assert not _read(pair / "donor.tif")[:, 91:104].any()
    assert _read(pair / "donor.tif")[:, 20:80].all()
    assert (out_dir / "masks" / f"{DATES[0]}_B_inside_land.tif").is_file()
    correction = _read(outputs[0])
    assert np.isnan(correction[:, 122:138]).all()
    assert np.isfinite(correction[25:-25, 25:100]).all()


def test_mask_water_needs_a_land_mask(stack):
    with pytest.raises(ValueError, match="needs a land mask"):
        run_main_diff_estimation(**stack, options=_options(mask_water=True))


@pytest.mark.usefixtures("unwrap_calls")
def test_switching_mask_water_stops_a_resume(stack, tmp_path):
    run_main_diff_estimation(**stack, options=_options())
    with pytest.raises(ValueError, match="used different"):
        run_main_diff_estimation(
            **stack,
            options=_options(mask_water=True),
            land_mask_file=_water_strip(tmp_path),
        )


@pytest.mark.usefixtures("unwrap_calls")
def test_land_mask_is_ignored_without_mask_water(stack, tmp_path):
    run_main_diff_estimation(
        **stack, options=_options(), land_mask_file=_water_strip(tmp_path)
    )
    assert not list((stack["out_dir"] / "masks").glob("*_land.tif"))


def _outage_on_middle_date(stack, columns_m=(1600.0, 3200.0)):
    """Correlation 0.1 over an x range in both bands for the pairs with DATES[1]."""
    for band, shape, transform in (
        ("A", SHAPE_A, TRANSFORM_A),
        ("B", SHAPE_B, TRANSFORM_B),
    ):
        x, _ = _xy(shape, transform)
        cor = np.where((x > columns_m[0]) & (x < columns_m[1]), 0.1, 0.9).astype("f4")
        for i, j in ((0, 1), (1, 2)):
            _write(
                stack["out_dir"].parent / band / f"{DATES[i]}_{DATES[j]}.cor.tif",
                cor,
                transform,
            )


@pytest.mark.usefixtures("unwrap_calls")
def test_mask_epoch_outage_drops_one_dates_bad_area_from_its_donors(stack):
    _outage_on_middle_date(stack)
    run_main_diff_estimation(
        **stack,
        options=_options(
            mask_epoch_outage=True,
            epoch_outage_sigma_m=40.0,
            correlation_threshold=0.05,
            keep_intermediates=True,
        ),
    )

    out_dir = stack["out_dir"]
    with_date = _read(out_dir / "pairs" / f"{DATES[0]}_{DATES[1]}" / "donor.tif")
    spanning = _read(out_dir / "pairs" / f"{DATES[0]}_{DATES[2]}" / "donor.tif")
    inside = _read(out_dir / "pairs" / f"{DATES[0]}_{DATES[1]}" / "inside.tif")
    # B columns 45-75 lie in x 1800-3000 m
    assert not with_date[:, 45:75].any()
    assert with_date[:, 5:35].all()
    assert spanning[:, 45:75].all()
    assert inside[:, 45:75].all()
    outage = sorted(p.name for p in (out_dir / "masks").glob("*_outage.tif"))
    assert outage == [
        f"{DATES[1]}_A_valid_outage.tif",
        f"{DATES[1]}_B_valid_outage.tif",
    ]


@pytest.mark.usefixtures("unwrap_calls")
def test_mask_epoch_outage_off_keeps_the_bad_area_in_the_donors(stack):
    _outage_on_middle_date(stack)
    run_main_diff_estimation(
        **stack,
        options=_options(
            mask_epoch_outage=False,
            epoch_outage_sigma_m=40.0,
            correlation_threshold=0.05,
            keep_intermediates=True,
        ),
    )

    out_dir = stack["out_dir"]
    with_date = _read(out_dir / "pairs" / f"{DATES[0]}_{DATES[1]}" / "donor.tif")
    assert with_date[:, 45:75].all()
    assert not list((out_dir / "masks").glob("*_outage.tif"))


@pytest.mark.usefixtures("unwrap_calls")
def test_mask_epoch_outage_is_a_no_op_on_a_coherent_stack(stack):
    run_main_diff_estimation(**stack, options=_options(mask_epoch_outage=True))
    assert not list((stack["out_dir"] / "masks").glob("*_outage.tif"))


def _with_unwrapped_a(stack, folder, edit=None):
    """Band A inputs plus unwrapped A = the wrapped phase, optionally edited."""
    folder.mkdir()
    unwrapped = []
    for k, ifg in enumerate(stack["band_a"].interferograms):
        phase = np.angle(_read(ifg)).astype(np.float32)
        if edit is not None:
            phase = edit(k, phase)
        unwrapped.append(
            _write(
                folder / Path(ifg).name.replace(".int", ".unw"),
                phase,
                TRANSFORM_A,
                np.nan,
            )
        )
    band_a = stack["band_a"]
    return {
        **stack,
        "band_a": BandInputs(
            band_a.interferograms, band_a.correlations, band_a.similarity, unwrapped
        ),
    }


def test_reuse_a_unwrap_skips_the_a_unwrap_and_gives_the_same_correction(
    stack, unwrap_calls, tmp_path
):
    own = run_main_diff_estimation(**stack, options=_options())
    assert len(unwrap_calls) == 2 * len(PAIRS)

    unwrap_calls.clear()
    reused = run_main_diff_estimation(
        **{**_with_unwrapped_a(stack, tmp_path / "unw"), "out_dir": tmp_path / "reuse"},
        options=_options(reuse_a_unwrap=True),
    )
    assert len(unwrap_calls) == len(PAIRS)
    assert all(Path(p).stem.startswith("D") for p in unwrap_calls), unwrap_calls
    for a, b in zip(own, reused, strict=True):
        x, y = _read(a), _read(b)
        assert np.isfinite(y).any()
        np.testing.assert_allclose(y, x, atol=1e-4 * np.nanmax(np.abs(x)))


@pytest.mark.usefixtures("unwrap_calls")
def test_reuse_a_unwrap_takes_the_product_phase(stack, tmp_path):
    own = run_main_diff_estimation(**stack, options=_options())

    def add_cycle_east(k, phase):
        if k == 0:
            phase[:, 3 * SHAPE_A[1] // 4 :] += 2 * np.pi
        return phase

    reused = run_main_diff_estimation(
        **{
            **_with_unwrapped_a(stack, tmp_path / "unw", add_cycle_east),
            "out_dir": tmp_path / "reuse",
        },
        options=_options(reuse_a_unwrap=True),
    )
    diff = _read(reused[0]) - _read(own[0])
    west, east = diff[:, : SHAPE_A[1] // 2], diff[:, 7 * SHAPE_A[1] // 8 :]
    assert np.nanmax(np.abs(west)) < 1e-4
    assert np.nanmin(np.abs(east)) > 1e-3


@pytest.mark.usefixtures("unwrap_calls")
def test_reuse_a_unwrap_needs_unwrapped_a(stack):
    with pytest.raises(ValueError, match="needs unwrapped A"):
        run_main_diff_estimation(**stack, options=_options(reuse_a_unwrap=True))


@pytest.mark.usefixtures("unwrap_calls")
def test_reuse_a_unwrap_drops_donors_without_a_product_phase(stack, tmp_path):
    def hole(_k, phase):
        phase[:40, :40] = np.nan
        return phase

    out_dir = tmp_path / "reuse"
    run_main_diff_estimation(
        **{**_with_unwrapped_a(stack, tmp_path / "unw", hole), "out_dir": out_dir},
        options=_options(reuse_a_unwrap=True),
    )
    donors = [_read(p) for p in sorted(out_dir.glob("pairs/*/donor.tif"))]
    assert len(donors) == len(PAIRS)
    for donor in donors:
        assert not donor[:25, :25].any()
        assert donor[50:, 50:].all()
