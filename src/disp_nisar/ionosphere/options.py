"""DISP-specific settings for optional main-differential estimation."""

from typing import Literal

from dolphin.workflows.config import YamlModel
from pydantic import ConfigDict, Field, field_validator


class IonosphereFilterOptions(YamlModel):
    """Algorithm-file controls for filtering unwrapped ionospheric phase.

    Axis pairs are (row, column). Widths are Gaussian standard deviations
    in meters; kernel sizes, when supplied, are full odd lengths in pixels.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    method: Literal["guided", "smooth_iono", "robust"] = Field(
        "guided", description="Filter applied to the ionospheric phase"
    )
    sigma_m: tuple[float, float] | None = Field(
        None,
        description=(
            "Gaussian standard deviations (row, column) in meters. If None, uses"
            " smooth_sigma_m, or 2 km for the robust method"
        ),
    )
    kernel_size_px: tuple[int, int] | None = Field(
        None,
        description=(
            "Full odd kernel lengths (row, column) in pixels. If None, derived from"
            " sigma_m and truncate"
        ),
    )
    truncate: float = Field(
        4.0, gt=0, description="Kernel half-width, in standard deviations"
    )
    filling_method: Literal["nearest", "linear"] = Field(
        "nearest", description="How gaps in the guide are filled before filtering"
    )
    guide_filter_method: Literal["median_gaussian", "gaussian", "none"] = Field(
        "median_gaussian", description="Filter used to build the guide image"
    )
    guide_median_size: int = Field(
        3, ge=1, description="Median window of the guide, in pixels. Must be odd"
    )
    outlier_threshold: float | None = Field(
        3.5,
        gt=0,
        description=(
            "Reject samples this many robust deviations from the guide. If None,"
            " disables rejection"
        ),
    )
    outlier_min_scale_rad: float = Field(
        0.1, gt=0, description="Lower limit on the robust deviation, in radians"
    )
    donor_erosion_px: tuple[int, int] | None = Field(
        None,
        description=(
            "Extra exclusion radii (row, column) around invalid donors, in pixels. If"
            " None, uses (0, mask_erosion_px)"
        ),
    )
    restore_mask: bool = Field(
        False, description="Set pixels outside the donors back to NaN after filtering"
    )

    robust_min_support: float = Field(
        0.2,
        gt=0,
        le=1,
        description=(
            "Robust method: kernel support below which the coarse kernel is used"
        ),
    )
    robust_fallback_sigma_m: float = Field(
        10000.0, gt=0, description="Robust method: coarse kernel width, in meters"
    )
    robust_noise_weights: bool = Field(
        True,
        description="Robust method: weight pixels by their empirical noise over epochs",
    )
    robust_exclude_noise_factor: float | None = Field(
        3.0,
        gt=0,
        description=(
            "Robust method: exclude pixels noisier than this times the median. If None,"
            " noisy pixels are only down-weighted"
        ),
    )
    robust_near_range_exclude_km: float = Field(
        8.0,
        ge=0,
        description=(
            "Robust method: width of the near-range band left out of the screen and"
            " filled from the interior. Needs the incidence-angle layer. 0 disables it"
        ),
    )
    robust_clip_cycles: float | None = Field(
        0.2,
        gt=0,
        description=(
            "Robust method: drop pixels this many cycles from the coarse background."
            " If None, disables clipping"
        ),
    )
    robust_clip_block_m: float = Field(
        10000.0,
        gt=0,
        description="Robust method: block size of the coarse background, in meters",
    )
    robust_detrend: bool = Field(
        True,
        description=(
            "Robust method: remove a quadratic surface fitted to the sources before"
            " background clipping and smoothing, and add it back after"
        ),
    )
    robust_island_sigma: float | None = Field(
        None,
        gt=0,
        description=(
            "Robust method: a detached footprint piece whose median departs from a"
            " quadratic fit to the largest piece by more than this many robust"
            " deviations is not used as a source and takes the fit instead. If None,"
            " disables the check"
        ),
    )
    robust_island_max_fraction: float = Field(
        0.05,
        gt=0,
        le=1,
        description=(
            "Robust method: largest detached piece checked, as a fraction of the"
            " largest piece's area"
        ),
    )
    band_gain: bool = Field(
        False,
        description=(
            "Scale each band of the correction below 10 km by the share of it found"
            " in the same date's displacement: the regression slope of displacement"
            " on correction in that band, clipped to 0-1. The correction above 10 km"
            " is unchanged"
        ),
    )

    @field_validator("sigma_m")
    @classmethod
    def positive_widths(
        cls, value: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        """Require finite, positive Gaussian widths when explicitly supplied."""
        if value is not None and any(v <= 0 for v in value):
            raise ValueError("sigma_m widths must be positive")
        return value

    @field_validator("kernel_size_px")
    @classmethod
    def odd_kernel_sizes(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        """Require positive odd full kernel lengths."""
        if value is not None and any(v < 1 or v % 2 != 1 for v in value):
            raise ValueError("kernel_size_px lengths must be positive and odd")
        return value

    @field_validator("guide_median_size")
    @classmethod
    def odd_median_size(cls, value: int) -> int:
        """Keep the median guide centered on each pixel."""
        if value % 2 != 1:
            raise ValueError("guide_median_size must be odd")
        return value

    @field_validator("donor_erosion_px")
    @classmethod
    def nonnegative_erosion(
        cls, value: tuple[int, int] | None
    ) -> tuple[int, int] | None:
        """Require nonnegative erosion radii in pixels."""
        if value is not None and any(v < 0 for v in value):
            raise ValueError("donor_erosion_px must be nonnegative")
        return value


class IonosphereOptions(YamlModel):
    """Retain the existing estimator by default; main_diff is opt-in."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["main_side", "main_diff"] = Field(
        "main_side",
        description=(
            "Dual-band estimator. main_side runs the split-spectrum workflow on"
            " separately unwrapped bands; main_diff unwraps A and A*conj(B)"
        ),
    )
    mask_reduction: Literal["all_valid", "nearest"] = Field(
        "all_valid", description="How GSLC masks are reduced to the IFG grids"
    )
    correlation_threshold: float = Field(
        0.2, gt=0, le=1, description="Smallest correlation of a donor pixel"
    )
    similarity_threshold: float = Field(
        0.4, gt=0, le=1, description="Smallest phase similarity of a donor pixel"
    )
    min_valid_fraction: float = Field(
        1.0,
        gt=0,
        le=1,
        description="Valid area fraction needed to resample A onto the B grid",
    )
    min_phasor_magnitude: float = Field(
        0.1,
        gt=0,
        le=1,
        description="Smallest mean phasor magnitude when resampling A onto the B grid",
    )
    block_size: int = Field(
        256, ge=16, le=2048, description="Processing block size, in pixels"
    )
    mask_work_mb: int = Field(
        128, ge=16, description="Memory limit for reducing one GSLC mask, in MB"
    )
    smooth_sigma_m: float = Field(
        400.0,
        gt=0,
        allow_inf_nan=False,
        description="Gaussian width in meters, used if filtering.sigma_m is None",
    )
    mask_erosion_px: int = Field(
        3,
        ge=0,
        description=(
            "Column erosion in pixels, used if filtering.donor_erosion_px is None"
        ),
    )
    mask_water: bool = Field(
        False,
        description=(
            "Remove water from the donors and the unwrapping footprint of both bands,"
            " so neither band is unwrapped across water. Needs a land mask"
        ),
    )
    mask_epoch_outage: bool = Field(
        True,
        description=(
            "Remove from an acquisition's donors, in both bands, the areas where the"
            " pairs that contain it decorrelate while the pairs that span it do not"
        ),
    )
    epoch_outage_sigma_m: float = Field(
        2000.0,
        gt=0,
        description="Smoothing of pair correlations for the outage test, in meters",
    )
    epoch_outage_min_correlation: float = Field(
        0.6,
        gt=0,
        le=1,
        description="Smallest median correlation of the spanning pairs to look at",
    )
    epoch_outage_ratio: float = Field(
        0.5,
        gt=0,
        lt=1,
        description=(
            "An area is out when the acquisition's pairs fall below this fraction of"
            " the spanning pairs' median correlation"
        ),
    )
    filtering: IonosphereFilterOptions = Field(default_factory=IonosphereFilterOptions)
    nlooks: float = Field(
        5.0,
        gt=0,
        description=(
            "Effective looks for the correlation proxy; validate for the chosen PL"
            " settings"
        ),
    )
    d_looks: int = Field(
        10,
        ge=1,
        le=64,
        description=(
            "Unwrap the A*conj(B) phase on a grid this many times coarser than the B"
            " grid, then upsample. Guards against gross cycle errors at a small cost"
            " where native unwrapping does not fail. 1 unwraps it natively"
        ),
    )
    d_method: Literal["auto", "wrapped", "unwrap"] = Field(
        "auto",
        description=(
            "How the coarse A*conj(B) phase is made continuous. wrapped: no"
            " unwrapping; a normalized Gaussian of the donor phasors"
            " (d_wrapped_sigma_px), read about their circular mean. auto: wrapped"
            " when its result stays within d_wrapped_max_cycles of that mean and"
            " has no wrap; else wrapped with a planar ramp removed; else unwrap."
            " unwrap: the configured unwrapper"
        ),
    )
    d_wrapped_max_cycles: float = Field(
        0.35,
        gt=0,
        lt=0.5,
        description=(
            "For d_method='auto': largest departure of the filtered D from its"
            " circular mean (99.5th percentile of donors), in cycles"
        ),
    )
    d_wrapped_min_step_pixels: int = Field(
        10,
        ge=1,
        description=(
            "auto: neighbor steps over a quarter cycle, among coherent pixels, that"
            " mark a wrap and send the pair to unwrapping"
        ),
    )
    d_wrapped_sigma_px: float = Field(
        2.0,
        gt=0,
        le=50,
        description=(
            "Gaussian sigma, in coarse D pixels, of the filtered D that the wrapped"
            " and auto paths test and centre on"
        ),
    )
    d_wrapped_smooth: bool = Field(
        False,
        description=(
            "Wrapped and auto paths: keep the Gaussian-filtered D. When false, each"
            " donor keeps its own phase, unwrapped about the filtered D, and"
            " non-donor pixels are left for the upsampling to fill"
        ),
    )
    d_looks_min_fraction: float = Field(
        0.1,
        gt=0,
        le=1,
        description="Smallest donor fraction of a coarse block that counts as data",
    )
    n_workers: int = Field(
        1,
        ge=1,
        le=64,
        description=(
            "Processes for pair unwrapping, inversion windows, and per-output"
            " filtering. Each holds its unwrapper's memory or one full B-grid array."
            " Output does not depend on it"
        ),
    )
    resume: bool = Field(
        True, description="Reuse completed stages in the output folder"
    )
    keep_intermediates: bool = Field(
        False, description="Keep prepared rasters and unwrapper scratch files"
    )
