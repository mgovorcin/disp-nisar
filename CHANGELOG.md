# Unreleased

**Added**

- Initial workflows ported over time dolphin

**Changed**

- `ionosphere_options.smooth_detrend` (default on) fits a quadratic surface to the
  robust smoothing's sources, removes it before background clipping and smoothing, and
  adds it back. It changes the screen only near the footprint edges and in the
  near-range band. Set it to false for the previous result.
