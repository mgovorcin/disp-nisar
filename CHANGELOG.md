# Unreleased

**Added**

- Initial workflows ported over time dolphin

**Changed**

- Opt-in `ionosphere_options.method: main_diff` estimates the ionosphere from
  frequency A and A*conj(B). The default `main_side`
  keeps the split-spectrum workflow.
- `main_diff` unwraps A*conj(B) on a grid `ionosphere_options.d_looks` times coarser
  than the B grid (default 10), which stops most gross cycle errors. Set it to 1 for
  native unwrapping.
- `ionosphere_options.d_method` (default `auto`) filters the coarse A*conj(B) wrapped
  and checks the result; if the check fails it removes a planar ramp and checks
  again, and if that fails it unwraps. Each pair records the path it took in
  `D_path.txt`. Set it to `unwrap` for the previous result.
- The wrapped and auto D paths keep each coarse donor's own phase, unwrapped about
  the Gaussian-filtered D, instead of the filtered D. The filter still decides the
  path and the cycle. Set `ionosphere_options.d_wrapped_smooth` to true for the
  filtered D.
- The wrapped D filter, its coherence and its donor-density test pad the coarse grid
  with no-data instead of mirroring it, so pixels at the grid edge are no longer
  filled from reflected copies of themselves.
- `main_diff` runs in forward mode, and with compressed SLCs, on the pairs of real
  acquisitions that A and B share.
- `ionosphere_options.n_workers` runs `main_diff` pairs, inversion windows and
  per-output filtering in parallel processes, with the same output.
- The shipped historical and forward algorithm parameters set
  `ionosphere_options.filtering.method: robust` with a 2 km kernel, so a `main_diff`
  run uses the detrend, background clip, noise weights and 8 km near-range cut.
  They also set `ionosphere_options.mask_water: true`, which keeps water out of the
  `main_diff` unwrapping footprint, and `ionosphere_options.n_workers: 8`.
  `main_side` does not read these settings.
- `filtering.method: robust` smooths the `main_diff` screen with background clipping,
  empirical noise weights, a support floor and an 8 km near-range exclusion. The
  default filter is unchanged.
- `filtering.robust_detrend` (default on) fits a quadratic surface to the robust
  filter's sources, removes it before background clipping and smoothing, and adds it
  back. It changes the `robust` screen only near the footprint edges and in the
  near-range band. Set it to false for the previous result.
- `ionosphere_options.mask_epoch_outage` (default on) removes from an acquisition's
  `main_diff` donors, in both bands, the areas where the pairs that contain it
  decorrelate while the pairs that span it do not. Set it to false for the previous
  donors.
- `filtering.band_gain` (default off) scales each 0.5-10 km band of a date's
  `main_diff` correction by the share of it found in the same date's displacement
  (regression slope, clipped to 0-1), so bands the displacement does not show are
  not added to it. The correction above 10 km is unchanged. The gains are stored in
  the correction's `ionosphere_band_gains` tag.

**Fixed**

- Split-spectrum corrections were scaled by lambda/4pi after already being written
  in meters, leaving the ionosphere layer about 52 times too small.
- The validity mask is now built for runs without an ancillary water mask.
