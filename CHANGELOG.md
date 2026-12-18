# Unreleased

**Added**

- Initial workflows ported over time dolphin

**Changed**

- `ionosphere_options.smoothing: robust` (opt-in; default `legacy`) smooths the
  `main_diff` screen with background clipping, empirical noise weights, a support floor
  and an 8 km near-range exclusion filled from the interior.
- `ionosphere_options.d_looks` (default 1, native) unwraps the `main_diff` double
  difference on a grid that many looks coarser and upsamples the result.
- `main_diff` runs in forward mode on the common real-date pairs of A and B instead of
  requiring identical networks.
- `ionosphere_options.n_workers` runs `main_diff` pairs, inversion windows and the
  per-output fill and export in parallel processes, with bit-identical output.
- `main_diff` can write the per-epoch inverted D series (A minus B phase) for the
  epoch-QC line test.
- The background clip interpolates its block medians bilinearly instead of repeating
  them over each block, which removes a 10 km lattice from the screen.
- The algorithm parameter configs select the `main_diff` recipe: D at 10 looks,
  robust smoothing, an 8 km near-range cut and 8 workers.
- `ionosphere_options.smooth_detrend` (default on) fits a quadratic surface to the
  robust smoothing's sources, removes it before background clipping and smoothing, and
  adds it back. It changes the screen only near the footprint edges and in the
  near-range band. Set it to false for the previous result.
- `main_diff` builds the GSLC mask caches from direct chunk reads, inflating each
  distinct chunk once, and builds them for all dates in `n_workers` processes. The masks
  are byte-identical; on 28 dates one date drops from 346 s to 32 s.
