//! Pure Rust processing core for AstroDrizzle Studio.

pub mod avi;
pub mod bayer;
mod blas;
pub mod chromatic;
pub mod dataset;
pub mod derotation;
pub mod drizzle;
pub mod error;
pub mod export;
pub mod extractor;
pub mod fits;
pub mod image;
pub mod lunar_sampling;
pub mod numeric;
pub mod psf;
pub mod recommendations;
pub mod registration;
pub mod sequence;
pub mod ser;
pub mod sky;
pub mod types;

pub use bayer::{BayerChannelSlices, BayerMasks, bayer_channel_slices, bayer_masks};
pub use chromatic::{ChromaticOffsets, ChromaticScales, estimate_bayer_chromatic_alignment};
pub use dataset::{ExtractedDataset, MonoStack, Storage, Tensor3, Tensor4};
pub use derotation::{
    DerotationEstimate, MAX_AUTOMATIC_RATE_DEG_PER_MIN, calc_altaz_rate_deg_per_min,
    estimate_field_rotation,
};
pub use drizzle::{
    DrizzleKernel, DrizzleOptions, DrizzleResult, WeightStats, run_drizzle, run_lunar_drizzle,
};
pub use error::{CoreError, CoreResult};
pub use export::{
    ArrayViewDKind, DisplayImage, DisplayStretch, EXPORT_FILTERS, apply_display_stretch,
    export_source_stem, resolve_export_target, save_preview_png, write_tiff_uint16,
};
pub use extractor::{
    CancelFlag, ExtractOptions, ProgressCallback, TimestampRegion, brightest_binned_pixel,
    dilate_mask, extract_sequence, find_timestamp_regions, raw_plane_f64,
};
pub use fits::{
    FitsCard, FitsFrame, FitsHeader, FitsPixels, FitsValue, FloatImage, parse_fits_header,
    read_fits_frame_topdown, write_fits_float32,
};
pub use image::RawImage;
pub use lunar_sampling::{
    LunarAPSelection, LunarSamplingOptions, LunarSamplingPlan, build_lunar_sampling_plan,
    lunar_sampling_key,
};
pub use psf::{FwhmEstimate, FwhmKernel, FwhmMethod, FwhmOptions, measure_empirical_fwhm};
pub use recommendations::{
    KeepRecommendation, KeepRecommendationOptions, KernelKind, KernelRecommendation,
    KernelRecommendationOptions, quality_frame_weights, recommend_drizzle_params,
    recommend_keep_pct, recommend_lunar_drizzle_params,
};
pub use registration::{AlignmentResult, LunarAPData, align_and_score};
pub use sequence::{
    BAYER_PATTERNS, FITS_EXPORT_CREATOR, FitsSequence, FrameSequence, SequenceInfo, SequenceKind,
};
pub use ser::{FrameRead, SerInfo, SerReader};
pub use sky::border_connected;
pub use types::{BayerPattern, TargetMode, Version};

/// User-visible core version retained during the migration.
pub const VERSION: &str = "1.3.17";
pub use avi::{AviInfo, AviReader};
