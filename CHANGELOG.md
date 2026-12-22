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
- `main_diff` runs in forward mode on the common real-date pairs of A and B, with B
  phase-linked only on the real acquisitions.
- `ionosphere_options.n_workers` runs `main_diff` pairs, inversion windows and
  per-output filtering in parallel processes, with the same output.
- `filtering.method: robust` smooths the `main_diff` screen with background clipping,
  empirical noise weights, a support floor and an 8 km near-range exclusion. The
  default filter is unchanged.
- The robust filter's near-range exclusion is measured in incidence angle from the
  swath's near-range edge, with the swath taken from the GSLC masks before land
  masking. Coasts and frame ends no longer widen it. Earlier filtered outputs are
  regenerated on resume.
- `filtering.robust_detrend` (default on) fits a quadratic surface to the robust
  filter's sources, removes it before background clipping and smoothing, and adds it
  back. It changes the `robust` screen only near the footprint edges and in the
  near-range band. Set it to false for the previous result.
- `ionosphere_options.mask_epoch_outage` (default on) removes from an acquisition's
  `main_diff` donors, in both bands, the areas where the pairs that contain it
  decorrelate while the pairs that span it do not. Set it to false for the previous
  donors.

**Fixed**

- Split-spectrum corrections were scaled by lambda/4pi after already being written
  in meters, leaving the ionosphere layer about 52 times too small.
- The validity mask is now built for runs without an ancillary water mask.
