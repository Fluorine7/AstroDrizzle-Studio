# AstroDrizzle Studio Glossary

| Original term | Meaning | Rust name |
| --- | --- | --- |
| Core | Image-format, extraction, registration, derotation, reconstruction, recommendation, and export logic | `core-rs` crate |
| FrameSequence | Uniform reader for a FITS directory, SER file, or AVI file | `FrameSequence` |
| SER | LUCAM-RECORDER raw frame stream used by planetary cameras | `SerReader`, `SerInfo` |
| FITS frame | A two-dimensional raw sensor image from a FITS directory | `FitsFrame` |
| ExtractedDataset | Cropped frames plus origins, centroids, timestamps, quality fields, masks, and inclusion state | `ExtractedDataset` |
| Origin | Top-left sensor coordinate of an extracted crop | `Origin` |
| Centroid | Estimated target center in sensor coordinates | `Centroid` |
| Included | Whether a frame remains eligible for alignment statistics and stacking | `included` |
| Static mask | Per-pixel valid-target mask that excludes persistent background objects | `static_masks` |
| Planet mode | Compact drifting target tracking workflow | `TargetMode::Planet` |
| Lunar mode | Extended lunar or solar surface workflow with AP registration | `TargetMode::Lunar` |
| Transit mode | High-speed station or aircraft-like pass workflow with background subtraction | `TargetMode::Transit` |
| AP | Alignment point, a local registration and selection region | `AlignmentPoint` |
| AlignmentResult | Per-frame shifts, gains, quality values, Bayer offsets, reference model, and optional AP data | `AlignmentResult` |
| Shift | Estimated frame translation in extracted crop coordinates | `shifts_xy` |
| Alpha | Per-frame photometric gain used during projection | `alphas` |
| Quality score | Matched-filter or structural quality measure used for frame selection | `quality_score` |
| Drizzle | Weighted subpixel resampling into a supersampled output grid | `drizzle` module |
| Pixel fraction | Square-kernel footprint parameter | `pixfrac` |
| Gaussian parameter | Gaussian kernel width sigma in output pixels | `sigma` |
| Kernel recommendation | Recommended kernel and parameter derived from subpixel coverage | `KernelRecommendation` |
| Keep percentage | Percentage of valid frames retained for stacking | `KeepRecommendation` |
| Weight map | Sum of projected sample weights for each output pixel | `weight_map` |
| Field derotation | Compensation for Alt-Az field rotation across a capture | `DerotationEstimate` |
| Epoch offset | User-selected field-angle offset at the reference epoch | `epoch_offset_deg` |
| Bayer pattern | Top-left 2x2 CFA arrangement | `BayerPattern` |
| CFA phase | Red, green, and blue sublattice sampling positions | `CfaPhase` |
| Chromatic alignment | R and B translation and magnification correction relative to G | `ChromaticAlignment` |
| Lunar sampling plan | Per-AP selected frames, weights, phases, and projection metadata | `LunarSamplingPlan` |
| FWHM | Full width at half maximum of the estimated PSF | `FwhmEstimate` |
| BXT PSF recommendation | FWHM value presented for PixInsight BlurXTerminator | `FwhmEstimate::diameter_px` |
| Weighted stacking | Whether projected frames use quality-dependent scalar weights | `use_quality_weights` |
| Flux normalization | Per-frame brightness normalization before combining frames | `use_flux_norm` |
| Transit detail | Optional recovery of high-frequency edge detail from sharp frames | `preserve_transit_detail` |
| Transit chroma smoothing | Optional suppression of local transit color mottling | `smooth_transit_chroma` |
