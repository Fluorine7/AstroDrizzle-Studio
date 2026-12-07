//! Single-pass Drizzle reconstruction in top-down output coordinates.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array2, Array3, ArrayD, ArrayView2, s};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

use crate::numeric::{fft2_forward, fft2_inverse_normalized, median};
use crate::{
    AlignmentResult, CancelFlag, CoreError, CoreResult, ExtractedDataset, FwhmKernel, FwhmOptions,
    LunarSamplingOptions, LunarSamplingPlan, MonoStack, ProgressCallback, TargetMode,
    bayer_channel_slices, build_lunar_sampling_plan, lunar_sampling_key, measure_empirical_fwhm,
};

const COVERAGE_MIN: f32 = 1e-12;
const GAUSSIAN_TRUNCATION: f64 = 2.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrizzleKernel {
    Square,
    Gaussian,
}

impl DrizzleKernel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Square => "square",
            Self::Gaussian => "gaussian",
        }
    }
}

#[derive(Clone)]
pub struct DrizzleOptions {
    pub scale: f64,
    pub out_size: usize,
    /// Optional (height, width) override for a rectangular output.
    pub out_hw: Option<(usize, usize)>,
    pub kernel: DrizzleKernel,
    /// Square drop width or Gaussian sigma in native pixels.
    pub param: f64,
    pub use_flux_norm: bool,
    pub use_quality_weights: bool,
    pub use_rgb_align: bool,
    pub derot_rate_deg_per_min: f64,
    pub epoch_offset_deg: f64,
    /// Selection is supplied by the caller. This fraction is used for result metadata.
    pub keep_frac: Option<f64>,
    pub preserve_transit_detail: bool,
    pub smooth_transit_chroma: bool,
    pub progress_cb: Option<Arc<ProgressCallback>>,
    pub cancel_flag: Option<Arc<CancelFlag>>,
}

impl Default for DrizzleOptions {
    fn default() -> Self {
        Self {
            scale: 2.0,
            out_size: 256,
            out_hw: None,
            kernel: DrizzleKernel::Gaussian,
            param: 0.35,
            use_flux_norm: true,
            use_quality_weights: false,
            use_rgb_align: true,
            derot_rate_deg_per_min: 0.0,
            epoch_offset_deg: 0.0,
            keep_frac: None,
            preserve_transit_detail: false,
            smooth_transit_chroma: false,
            progress_cb: None,
            cancel_flag: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightStats {
    pub min: f32,
    pub mean: f32,
    pub cv: f64,
    pub zeros: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DrizzleResult {
    /// Top-down, linear image relative to the sensor maximum, in HW or HWC order.
    pub image_0to1: ArrayD<f32>,
    pub weight_map: ArrayD<f32>,
    pub weight_stats: BTreeMap<&'static str, WeightStats>,
    /// The theoretical sampling floor until the empirical PSF estimators are available.
    pub est_fwhm_px: f64,
    pub est_fwhm_method: &'static str,
    pub est_fwhm_detail: String,
    pub used_frames: usize,
    pub scale: f64,
    pub out_size: usize,
    pub kernel: DrizzleKernel,
    pub param: f64,
    pub is_color: bool,
    pub out_h: usize,
    pub out_w: usize,
    pub transit_detail_frames: usize,
    pub keep_pct: u8,
}

#[derive(Clone, Copy)]
struct Footprint {
    kernel: DrizzleKernel,
    /// Full drop width (Square) or sigma (Gaussian) in output pixels.
    width: f64,
}

impl Footprint {
    fn axis_weight(self, target: f64, center: f64) -> f64 {
        match self.kernel {
            DrizzleKernel::Square => {
                let half = 0.5 * self.width;
                ((center + half).min(target + 0.5) - (center - half).max(target - 0.5)).max(0.0)
            }
            DrizzleKernel::Gaussian => {
                let delta = target - center;
                if delta.abs() <= GAUSSIAN_TRUNCATION * self.width {
                    (-delta * delta * (0.5 / (self.width * self.width))).exp()
                } else {
                    0.0
                }
            }
        }
    }

    fn extent(self, cosine: f64, sine: f64) -> f64 {
        match self.kernel {
            DrizzleKernel::Square => 0.5 * self.width * (cosine.abs() + sine.abs()) + 0.5,
            DrizzleKernel::Gaussian => GAUSSIAN_TRUNCATION * self.width,
        }
    }
}

#[derive(Clone, Copy)]
struct Rotation {
    cosine: f64,
    sine: f64,
}

impl Rotation {
    fn new(angle_deg: f64) -> Self {
        let (sine, cosine) = angle_deg.to_radians().sin_cos();
        Self { cosine, sine }
    }
}

struct Accumulator {
    num: Array2<f32>,
    den: Array2<f32>,
}

impl Accumulator {
    fn new(shape: (usize, usize)) -> Self {
        Self {
            num: Array2::zeros(shape),
            den: Array2::zeros(shape),
        }
    }
}

#[derive(Clone, Copy)]
struct Samples<'a> {
    plane: ArrayView2<'a, f32>,
    mask: Option<ArrayView2<'a, u8>>,
    sample_weights: Option<ArrayView2<'a, f32>>,
    background: f64,
    alpha: f64,
    frame_weight: f64,
}

impl Samples<'_> {
    fn weight(self, y: usize, x: usize) -> f64 {
        self.mask.map_or(1.0, |mask| f64::from(mask[(y, x)]))
            * self
                .sample_weights
                .map_or(1.0, |weights| f64::from(weights[(y, x)]))
    }

    fn signal(self, y: usize, x: usize) -> f64 {
        f64::from(self.plane[(y, x)]) - self.background
    }
}

struct Projection<'a> {
    y: &'a [f64],
    x: &'a [f64],
    rotation: Option<Rotation>,
    footprint: Footprint,
}

struct CompactProjectionContext<'a> {
    dataset: &'a ExtractedDataset,
    alignment: &'a AlignmentResult,
    selected: &'a [usize],
    options: &'a DrizzleOptions,
    q_weights: &'a [f64],
    angles: &'a [f64],
    transforms: &'a [ChannelTransform],
    progress_cb: Option<&'a ProgressCallback>,
    progress_counter: &'a AtomicUsize,
    out_hw: (usize, usize),
    rotating: bool,
    n_ch: usize,
}

fn cancel_if_requested(cancel: Option<&CancelFlag>) -> CoreResult<()> {
    if cancel.is_some_and(|cancel| cancel()) {
        return Err(CoreError::Interrupted);
    }
    Ok(())
}

fn targets(center: f64, extent: f64, length: usize) -> RangeInclusive<usize> {
    let first = (center - extent).ceil().max(0.0);
    let last = (center + extent).floor().min((length - 1) as f64);
    if first <= last {
        first as usize..=last as usize
    } else {
        RangeInclusive::new(1, 0)
    }
}

/// Preserve the separable path's float32 weights and tap order.
fn axis_taps(
    centers: &[f64],
    footprint: Footprint,
    length: usize,
    frame_weight: f64,
    regular: bool,
) -> Vec<(usize, usize, f32)> {
    let extent = footprint.extent(1.0, 0.0);
    let mut taps = Vec::new();
    let first = centers[0];
    let first_rounded = (first + 0.5).floor();
    for (sample, &center) in centers.iter().enumerate() {
        let rounded = if regular {
            first_rounded + sample as f64 * (centers[1] - first).round_ties_even()
        } else {
            (center + 0.5).floor()
        };
        let shift = rounded - first_rounded;
        let tap_center = if regular { first + shift } else { center };
        for pixel in targets(tap_center, extent + if regular { 1.0 } else { 0.0 }, length) {
            let weight = if regular {
                footprint.axis_weight(pixel as f64 - shift, first)
            } else {
                footprint.axis_weight(pixel as f64, center)
            };
            if weight > 0.0 {
                taps.push((
                    pixel as isize - rounded as isize,
                    sample,
                    pixel,
                    (weight * frame_weight) as f32,
                ));
            }
        }
    }
    taps.sort_unstable_by_key(|&(offset, sample, _, _)| (offset, sample));
    taps.into_iter()
        .map(|(_, sample, pixel, weight)| (sample, pixel, weight))
        .collect()
}

fn visible_axis(centers: &[f64], footprint: Footprint, length: usize) -> std::ops::Range<usize> {
    // The Python fast path uses the first retained coordinate as the lattice phase.
    let extent = footprint.extent(1.0, 0.0);
    let radius = if footprint.kernel == DrizzleKernel::Gaussian {
        (extent + 0.5).ceil()
    } else {
        extent.ceil()
    };
    let visible =
        |center: f64| center + radius + 0.5 >= 0.0 && center - radius - 0.5 < length as f64;
    let start = centers
        .iter()
        .position(|&center| visible(center))
        .unwrap_or(centers.len());
    let end = start
        + centers[start..]
            .iter()
            .take_while(|&&center| visible(center))
            .count();
    start..end
}

fn integer_pitch(centers: &[f64]) -> bool {
    if centers.len() < 2 {
        return false;
    }
    let step = centers[1] - centers[0];
    step.round_ties_even() >= 1.0
        && (step - step.round_ties_even()).abs() < 1e-9
        && centers
            .windows(2)
            .all(|pair| (pair[1] - pair[0] - step).abs() <= 1e-9)
}

fn splat_separable(
    out: &mut Accumulator,
    samples: Samples<'_>,
    projection: &Projection<'_>,
    cancel: Option<&CancelFlag>,
) -> CoreResult<bool> {
    let (oh, ow) = out.num.dim();
    let x_range = visible_axis(projection.x, projection.footprint, ow);
    let y_range = visible_axis(projection.y, projection.footprint, oh);
    let x = &projection.x[x_range.clone()];
    let y = &projection.y[y_range.clone()];
    if x.is_empty() || y.is_empty() {
        return Ok(false);
    }
    let regular = integer_pitch(x) && integer_pitch(y);
    let x_taps = axis_taps(x, projection.footprint, ow, 1.0, regular);
    let y_taps = axis_taps(y, projection.footprint, oh, samples.frame_weight, regular);
    if x_taps.is_empty() || y_taps.is_empty() {
        return Ok(false);
    }
    let mut horizontal = Accumulator::new((y.len(), ow));
    let flux = f64::from((1.0 / samples.alpha) as f32);
    for row in 0..y.len() {
        if row % 64 == 0 {
            cancel_if_requested(cancel)?;
        }
        let sy = y_range.start + row;
        for &(col, tx, weight) in &x_taps {
            let sx = x_range.start + col;
            let mask = samples.weight(sy, sx) as f32;
            let value = (samples.signal(sy, sx) * flux) as f32 * mask;
            horizontal.num[(row, tx)] += weight * value;
            horizontal.den[(row, tx)] += weight * mask;
        }
    }
    for (sy, ty, weight) in y_taps {
        for x in 0..ow {
            out.num[(ty, x)] += weight * horizontal.num[(sy, x)];
            out.den[(ty, x)] += weight * horizontal.den[(sy, x)];
        }
    }
    Ok(true)
}

fn rotated_square_overlap(dx: f64, dy: f64, rotation: Rotation, half: f64) -> f64 {
    let Rotation { cosine, sine } = rotation;
    if cosine.abs().min(sine.abs()) <= 1e-14 {
        let axis = |delta: f64| (half.min(delta + 0.5) - (-half).max(delta - 0.5)).max(0.0);
        return axis(dx) * axis(dy);
    }
    let axes = cosine.abs() + sine.abs();
    let drop_extent = half * axes;
    let pixel_extent = 0.5 * axes;
    let local_x = (cosine * dx + sine * dy).abs();
    let local_y = (-sine * dx + cosine * dy).abs();
    let area = (2.0 * half).powi(2);
    if dx.abs() >= drop_extent + 0.5
        || dy.abs() >= drop_extent + 0.5
        || local_x >= half + pixel_extent
        || local_y >= half + pixel_extent
    {
        return 0.0;
    }
    if dx.abs() + drop_extent <= 0.5 && dy.abs() + drop_extent <= 0.5 {
        return area;
    }
    if local_x + pixel_extent <= half && local_y + pixel_extent <= half {
        return 1.0;
    }

    // Integrate the pixel-clipped height along the four oriented edges (Green's theorem).
    let left = dx - 0.5;
    let right = left + 1.0;
    let bottom = dy - 0.5;
    let mut start_x = half * (sine - cosine);
    let mut start_y = -half * (sine + cosine);
    let ex = 2.0 * half * cosine;
    let ey = 2.0 * half * sine;
    let mut integral = 0.0;
    for (x, y) in [(ex, ey), (-ey, ex), (-ex, -ey), (ey, -ex)] {
        if x != 0.0 {
            let a = (left - start_x) / x;
            let b = (right - start_x) / x;
            let t0 = a.min(b).clamp(0.0, 1.0);
            let t1 = a.max(b).clamp(0.0, 1.0);
            let z0 = start_y + y * t0 - bottom;
            let z1 = start_y + y * t1 - bottom;
            let lower = z0.min(z1);
            let upper = z0.max(z1);
            let lo = lower.clamp(0.0, 1.0);
            let hi = upper.clamp(0.0, 1.0);
            let ramp = 0.5 * (hi + lo) * (hi - lo);
            let plateau = (upper - lower.max(1.0)).max(0.0);
            let mean = if upper > lower {
                (ramp + plateau) / (upper - lower)
            } else {
                lo
            };
            integral -= x * (t1 - t0) * mean;
        }
        start_x += x;
        start_y += y;
    }
    integral.clamp(0.0, area.min(1.0))
}

fn splat_rotated(
    out: &mut Accumulator,
    samples: Samples<'_>,
    projection: &Projection<'_>,
    rotation: Rotation,
    cancel: Option<&CancelFlag>,
) -> CoreResult<bool> {
    let (oh, ow) = out.num.dim();
    let extent = projection.footprint.extent(rotation.cosine, rotation.sine);
    let mut used = false;
    let mut x_taps = Vec::new();
    for (sy, &y) in projection.y.iter().enumerate() {
        if sy % 32 == 0 {
            cancel_if_requested(cancel)?;
        }
        for (sx, &x) in projection.x.iter().enumerate() {
            let weight = samples.weight(sy, sx) * samples.frame_weight;
            if weight <= 0.0 {
                continue;
            }
            let cx = rotation.cosine * x - rotation.sine * y + ow as f64 / 2.0;
            let cy = rotation.sine * x + rotation.cosine * y + oh as f64 / 2.0;
            let rows = targets(cy, extent, oh);
            let cols = targets(cx, extent, ow);
            if rows.is_empty() || cols.is_empty() {
                continue;
            }
            let value = samples.signal(sy, sx) / samples.alpha * weight;
            match projection.footprint.kernel {
                DrizzleKernel::Gaussian => {
                    x_taps.clear();
                    x_taps
                        .extend(cols.map(|x| (x, projection.footprint.axis_weight(x as f64, cx))));
                    for y in rows {
                        let wy = projection.footprint.axis_weight(y as f64, cy);
                        for &(x, wx) in &x_taps {
                            used |= accumulate(out, y, x, wy * wx, value, weight);
                        }
                    }
                }
                DrizzleKernel::Square => {
                    let half = 0.5 * projection.footprint.width;
                    for y in rows {
                        for x in cols.clone() {
                            let area = rotated_square_overlap(
                                x as f64 - cx,
                                y as f64 - cy,
                                rotation,
                                half,
                            );
                            used |= accumulate(out, y, x, area, value, weight);
                        }
                    }
                }
            }
        }
    }
    Ok(used)
}

#[inline]
fn accumulate(
    out: &mut Accumulator,
    y: usize,
    x: usize,
    area: f64,
    value: f64,
    weight: f64,
) -> bool {
    if area <= 0.0 {
        return false;
    }
    let num = &mut out.num[(y, x)];
    let den = &mut out.den[(y, x)];
    *num = (f64::from(*num) + area * value) as f32;
    *den = (f64::from(*den) + area * weight) as f32;
    true
}

fn splat(
    out: &mut Accumulator,
    samples: Samples<'_>,
    projection: &Projection<'_>,
    cancel: Option<&CancelFlag>,
) -> CoreResult<bool> {
    match projection.rotation {
        Some(rotation) => splat_rotated(out, samples, projection, rotation, cancel),
        None => splat_separable(out, samples, projection, cancel),
    }
}

fn project_compact_channel(
    context: &CompactProjectionContext<'_>,
    channel: usize,
    out: &mut Accumulator,
) -> CoreResult<()> {
    let dataset = context.dataset;
    let alignment = context.alignment;
    let options = context.options;
    let rgb = dataset.rgb_crops.as_ref();
    let bayer = dataset.is_color && rgb.is_none();
    let MonoStack::F32(crops) = &dataset.crops;
    let cfa = bayer_channel_slices(dataset.bayer_pattern);
    let (slices, stride): ([&[(usize, usize)]; 3], usize) = if bayer {
        ([&[cfa.red], &[cfa.green1, cfa.green2], &[cfa.blue]], 2)
    } else {
        ([&[(0, 0)]; 3], 1)
    };
    let scale = options.scale;
    let base_footprint = Footprint {
        kernel: options.kernel,
        width: scale * options.param,
    };
    let (out_h, out_w) = context.out_hw;
    let output_center = if context.rotating {
        [0.0; 2]
    } else {
        [out_w as f64 / 2.0, out_h as f64 / 2.0]
    };
    let total = context.n_ch * context.selected.len();
    let progress_interval = (total / 20).max(1);
    let cancel = options.cancel_flag.as_deref();
    let chromatic = context.transforms[channel];
    let footprint = Footprint {
        width: base_footprint.width / chromatic.magnification,
        ..base_footprint
    };

    for (j, &k) in context.selected.iter().enumerate() {
        cancel_if_requested(cancel)?;
        let rotation = context.rotating.then(|| Rotation::new(context.angles[j]));
        let [origin_x, origin_y] = dataset.origins[k].map(f64::from);
        let [cx, cy] = alignment.shifts_xy[k];
        let alpha = if options.use_flux_norm {
            alignment.alphas[k]
        } else {
            1.0
        };
        if !cx.is_finite() || !cy.is_finite() || !alpha.is_finite() {
            return Err(CoreError::invalid_data(
                "nonfinite frame alignment or flux scale",
            ));
        }
        let mono = if rgb.is_none() {
            Some(crops.frame(k)?)
        } else {
            None
        };
        let mask = dataset
            .static_masks
            .as_ref()
            .map(|mask| mask.frame(k))
            .transpose()?;
        let plane = match rgb {
            Some(rgb) => rgb.channel_view(k, channel)?,
            None => mono.ok_or_else(|| CoreError::invalid_data("missing Mono or Bayer frame"))?,
        };
        for (site, &(sy, sx)) in slices[channel].iter().enumerate() {
            let background = if rgb.is_some() {
                dataset
                    .rgb_bg_vals
                    .as_ref()
                    .map_or(0.0, |bg| bg[k][channel])
            } else {
                let slot = if bayer { [0, 1, 3][channel] + site } else { 0 };
                *dataset
                    .bg_vals
                    .get(k)
                    .and_then(|row| row.get(slot))
                    .ok_or_else(|| {
                        CoreError::invalid_data("missing background for Drizzle frame")
                    })?
            };
            let y = chromatic.axis_coordinates(AxisCoordinates {
                axis: 1,
                start: sy,
                stride,
                length: dataset.crop_h,
                center: cy - origin_y,
                sensor_center: dataset.sensor_height as f64 / 2.0,
                origin: origin_y,
                output_center: output_center[1],
                scale,
            });
            let x = chromatic.axis_coordinates(AxisCoordinates {
                axis: 0,
                start: sx,
                stride,
                length: dataset.crop_w,
                center: cx - origin_x,
                sensor_center: dataset.sensor_width as f64 / 2.0,
                origin: origin_x,
                output_center: output_center[0],
                scale,
            });
            if y.iter().chain(&x).any(|value| !value.is_finite()) || !footprint.width.is_finite() {
                return Err(CoreError::invalid_data("Drizzle projection overflows"));
            }
            let samples = Samples {
                plane: plane.slice(s![sy..;stride, sx..;stride]),
                mask: mask
                    .as_ref()
                    .map(|mask| mask.slice(s![sy..;stride, sx..;stride])),
                sample_weights: None,
                background,
                alpha: alpha.max(1e-3),
                frame_weight: context.q_weights[j],
            };
            let projection = Projection {
                y: &y,
                x: &x,
                rotation,
                footprint,
            };
            splat(out, samples, &projection, cancel)?;
        }
        let completed = context.progress_counter.fetch_add(1, Ordering::Relaxed) + 1;
        if (completed.is_multiple_of(progress_interval) || completed == total)
            && let Some(progress) = context.progress_cb
        {
            progress(
                10 + (82 * completed / total) as u8,
                &format!("Drizzle 投影 {completed}/{total} 通道帧"),
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ChannelTransform {
    offset: [f64; 2],
    magnification: f64,
}

impl ChannelTransform {
    fn new(alignment: &AlignmentResult, channel: usize, enabled: bool) -> CoreResult<Self> {
        let (offset, magnification) = if enabled && channel != 1 {
            (
                alignment.rgb_offsets_2x[channel],
                alignment.rgb_scales[channel],
            )
        } else {
            ([0.0; 2], 1.0)
        };
        if !magnification.is_finite()
            || magnification <= 0.0
            || !offset.iter().all(|x| x.is_finite())
        {
            return Err(CoreError::invalid_data("invalid Bayer chromatic transform"));
        }
        Ok(Self {
            offset,
            magnification,
        })
    }

    fn axis_coordinates(self, coordinates: AxisCoordinates) -> Vec<f64> {
        let AxisCoordinates {
            axis,
            start,
            stride,
            length,
            center,
            sensor_center,
            origin,
            output_center,
            scale,
        } = coordinates;
        let magnification = self.magnification;
        let dispersion = self.offset[axis] * (scale / 2.0);
        (start..length)
            .step_by(stride)
            .map(|sample| {
                if magnification == 1.0 {
                    (sample as f64 - center) * scale + output_center - dispersion
                } else {
                    // Invert the forward sensor-fixed transform before rotating about the target.
                    let offset =
                        0.5 * self.offset[axis] + (magnification - 1.0) * (origin - sensor_center);
                    ((sample as f64 - offset) / magnification - center) * scale + output_center
                }
            })
            .collect()
    }
}

struct AxisCoordinates {
    axis: usize,
    start: usize,
    stride: usize,
    length: usize,
    center: f64,
    sensor_center: f64,
    origin: f64,
    output_center: f64,
    scale: f64,
}

fn validate(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    selected: &[usize],
    options: &DrizzleOptions,
    out_hw: (usize, usize),
) -> CoreResult<()> {
    if selected.is_empty() {
        return Err(CoreError::invalid_data("no frames selected for Drizzle"));
    }
    let (h, w) = out_hw;
    if h <= 2 * (h / 8).max(4) || w <= 2 * (w / 8).max(4) {
        return Err(CoreError::invalid_data(
            "output dimensions leave an empty weight statistics region",
        ));
    }
    if h.checked_mul(w)
        .and_then(|n| n.checked_mul(3))
        .is_none_or(|n| n > isize::MAX as usize / size_of::<f64>())
    {
        return Err(CoreError::invalid_data(
            "Drizzle output dimensions overflow",
        ));
    }
    let width = options.scale * options.param;
    if !options.scale.is_finite()
        || options.scale <= 0.0
        || !options.param.is_finite()
        || options.param <= 0.0
        || !width.is_finite()
        || width <= 0.0
        || !options.derot_rate_deg_per_min.is_finite()
        || !options.epoch_offset_deg.is_finite()
        || options.keep_frac.is_some_and(|value| !value.is_finite())
        || !dataset.raw_max.is_finite()
    {
        return Err(CoreError::invalid_data(
            "invalid Drizzle reconstruction parameters",
        ));
    }

    let n = dataset.len();
    let MonoStack::F32(crops) = &dataset.crops;
    let (crop_h, crop_w) = (dataset.crop_h, dataset.crop_w);
    let expected = [n, crop_h, crop_w];
    if crop_h == 0
        || crop_w == 0
        || dataset
            .rgb_crops
            .as_ref()
            .map_or(crops.shape() != expected, |rgb| {
                rgb.shape() != [n, 3, crop_h, crop_w]
            })
        || dataset
            .static_masks
            .as_ref()
            .is_some_and(|mask| mask.shape() != expected)
        || dataset.timestamps_sec.len() != n
        || dataset.included.len() != n
        || alignment.shifts_xy.len() != n
        || (options.use_flux_norm && alignment.alphas.len() != n)
        || ((options.use_quality_weights
            || (dataset.mode == TargetMode::Transit && options.preserve_transit_detail))
            && alignment.quality_score.len() != n)
        || dataset
            .rgb_bg_vals
            .as_ref()
            .is_some_and(|bg| dataset.rgb_crops.is_some() && bg.len() != n)
        || selected.iter().any(|&k| k >= n)
    {
        return Err(CoreError::invalid_data(
            "invalid frame indices or inconsistent Drizzle inputs",
        ));
    }
    Ok(())
}

/// Reconstruct the selected frames in their supplied order. The dataset defines
/// the CFA pattern and whether the source is Mono, Bayer, or decoded RGB.
pub fn run_drizzle(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    selected: &[usize],
    options: &DrizzleOptions,
) -> CoreResult<DrizzleResult> {
    if alignment.lunar_ap.is_some() {
        let is_color = dataset.is_color && dataset.rgb_crops.is_none();
        let plan = build_lunar_sampling_plan(
            dataset,
            alignment,
            selected,
            is_color,
            dataset.bayer_pattern,
            options.scale,
            &LunarSamplingOptions {
                keep_frac: options.keep_frac,
                use_quality_weights: options.use_quality_weights,
                use_rgb_align: options.use_rgb_align,
                derot_rate_deg_per_min: options.derot_rate_deg_per_min,
                epoch_offset_deg: options.epoch_offset_deg,
                cancel_flag: options.cancel_flag.clone(),
            },
        )?;
        return run_lunar_drizzle(dataset, alignment, selected, &plan, options);
    }
    let (h, w) = options
        .out_hw
        .unwrap_or((options.out_size, options.out_size));
    validate(dataset, alignment, selected, options, (h, w))?;
    let rgb = dataset.rgb_crops.as_ref();
    let bayer = dataset.is_color && rgb.is_none();
    let n_ch = if bayer || rgb.is_some() { 3 } else { 1 };
    let MonoStack::F32(crops) = &dataset.crops;
    let cfa = bayer_channel_slices(dataset.bayer_pattern);
    let (slices, stride): ([&[(usize, usize)]; 3], usize) = if bayer {
        ([&[cfa.red], &[cfa.green1, cfa.green2], &[cfa.blue]], 2)
    } else {
        ([&[(0, 0)]; 3], 1)
    };
    let scale = options.scale;
    let footprint = Footprint {
        kernel: options.kernel,
        width: scale * options.param,
    };
    let transforms = (0..n_ch)
        .map(|c| ChannelTransform::new(alignment, c, bayer && options.use_rgb_align))
        .collect::<CoreResult<Vec<_>>>()?;
    let angles = rotation_angles(dataset, selected, options)?;
    let rotating = angles.iter().any(|angle| angle.abs() > 1e-4);
    let output_center = if rotating {
        [0.0; 2]
    } else {
        [w as f64 / 2.0, h as f64 / 2.0]
    };
    let q_weights = if options.use_quality_weights {
        let scores: Vec<_> = selected
            .iter()
            .map(|&k| alignment.quality_score[k])
            .collect();
        if scores.iter().any(|score| !score.is_finite()) {
            return Err(CoreError::invalid_data("nonfinite Drizzle quality score"));
        }
        let median = median(&scores);
        scores
            .into_iter()
            .map(|score| (1.0 + 0.35 * (score - median)).clamp(0.4, 1.8))
            .collect()
    } else {
        vec![1.0; selected.len()]
    };

    let report = |percent, message: &str| {
        if let Some(cb) = &options.progress_cb {
            cb(percent, message);
        }
    };
    let cancel = options.cancel_flag.as_deref();
    cancel_if_requested(cancel)?;
    report(5, "开始 Drizzle 重建");
    let mut accumulators: Vec<_> = (0..n_ch).map(|_| Accumulator::new((h, w))).collect();
    let mut detail = if dataset.mode == TargetMode::Transit && options.preserve_transit_detail {
        DetailStack::new(
            selected,
            &alignment.quality_score,
            scale,
            (dataset.crop_h, dataset.crop_w),
            (h, w),
        )
    } else {
        None
    };
    if detail.is_none() && n_ch > 1 && selected.len() >= 20 {
        let progress_counter = AtomicUsize::new(0);
        let context = CompactProjectionContext {
            dataset,
            alignment,
            selected,
            options,
            q_weights: &q_weights,
            angles: &angles,
            transforms: &transforms,
            progress_cb: options.progress_cb.as_deref(),
            progress_counter: &progress_counter,
            out_hw: (h, w),
            rotating,
            n_ch,
        };
        accumulators
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(channel, out)| project_compact_channel(&context, channel, out))?;
    } else {
        let progress_interval = (selected.len() / 20).max(1);
        for (j, &k) in selected.iter().enumerate() {
            cancel_if_requested(cancel)?;
            let rotation = rotating.then(|| Rotation::new(angles[j]));
            let [origin_x, origin_y] = dataset.origins[k].map(f64::from);
            let [cx, cy] = alignment.shifts_xy[k];
            let alpha = if options.use_flux_norm {
                alignment.alphas[k]
            } else {
                1.0
            };
            if !cx.is_finite() || !cy.is_finite() || !alpha.is_finite() {
                return Err(CoreError::invalid_data(
                    "nonfinite frame alignment or flux scale",
                ));
            }
            let mono = if rgb.is_none() {
                Some(crops.frame(k)?)
            } else {
                None
            };
            let mask = dataset
                .static_masks
                .as_ref()
                .map(|mask| mask.frame(k))
                .transpose()?;
            for (c, out) in accumulators.iter_mut().enumerate() {
                let chromatic = transforms[c];
                let channel_footprint = Footprint {
                    width: footprint.width / chromatic.magnification,
                    ..footprint
                };
                let plane = match rgb {
                    Some(rgb) => rgb.channel_view(k, c)?,
                    None => {
                        mono.ok_or_else(|| CoreError::invalid_data("missing Mono or Bayer frame"))?
                    }
                };
                for (site, &(sy, sx)) in slices[c].iter().enumerate() {
                    let background = if rgb.is_some() {
                        dataset.rgb_bg_vals.as_ref().map_or(0.0, |bg| bg[k][c])
                    } else {
                        let slot = if bayer { [0, 1, 3][c] + site } else { 0 };
                        *dataset
                            .bg_vals
                            .get(k)
                            .and_then(|row| row.get(slot))
                            .ok_or_else(|| {
                                CoreError::invalid_data("missing background for Drizzle frame")
                            })?
                    };
                    let y = chromatic.axis_coordinates(AxisCoordinates {
                        axis: 1,
                        start: sy,
                        stride,
                        length: dataset.crop_h,
                        center: cy - origin_y,
                        sensor_center: dataset.sensor_height as f64 / 2.0,
                        origin: origin_y,
                        output_center: output_center[1],
                        scale,
                    });
                    let x = chromatic.axis_coordinates(AxisCoordinates {
                        axis: 0,
                        start: sx,
                        stride,
                        length: dataset.crop_w,
                        center: cx - origin_x,
                        sensor_center: dataset.sensor_width as f64 / 2.0,
                        origin: origin_x,
                        output_center: output_center[0],
                        scale,
                    });
                    if y.iter().chain(&x).any(|value| !value.is_finite())
                        || !channel_footprint.width.is_finite()
                    {
                        return Err(CoreError::invalid_data("Drizzle projection overflows"));
                    }
                    let samples = Samples {
                        plane: plane.slice(s![sy..;stride, sx..;stride]),
                        mask: mask
                            .as_ref()
                            .map(|mask| mask.slice(s![sy..;stride, sx..;stride])),
                        sample_weights: None,
                        background,
                        alpha: alpha.max(1e-3),
                        frame_weight: q_weights[j],
                    };
                    let projection = Projection {
                        y: &y,
                        x: &x,
                        rotation,
                        footprint: channel_footprint,
                    };
                    splat(out, samples, &projection, cancel)?;
                    if c == usize::from(n_ch == 3)
                        && let Some(detail) = &mut detail
                    {
                        detail.project(
                            k,
                            samples,
                            &projection,
                            scale / chromatic.magnification,
                            cancel,
                        )?;
                    }
                }
            }
            if (j + 1) % progress_interval == 0 || j + 1 == selected.len() {
                let percent = 10 + (82 * (j + 1) / selected.len()) as u8;
                report(
                    percent,
                    &format!("Drizzle 投影 {}/{} 帧", j + 1, selected.len()),
                );
            }
        }
    }
    cancel_if_requested(cancel)?;
    let raw_max = dataset.raw_max.max(1e-6);
    for acc in &mut accumulators {
        ndarray::Zip::from(&mut acc.num)
            .and(&acc.den)
            .for_each(|num, &den| {
                *num = if den > COVERAGE_MIN {
                    (*num / den) / raw_max as f32
                } else {
                    0.0
                };
            });
    }
    if options.smooth_transit_chroma
        && dataset.mode == TargetMode::Transit
        && bayer
        && options.use_rgb_align
    {
        report(93, "正在修正 Bayer 重建的局部色块");
        smooth_transit_chroma(&mut accumulators, scale, cancel)?;
    }
    let transit_detail_frames =
        if let Some(detail) = detail.filter(|detail| detail.projected.len() >= 3) {
            report(94, "正在融合清晰帧的亮度细节");
            let count = detail.projected.len();
            if detail.blend(&mut accumulators, scale, raw_max, cancel)? {
                count
            } else {
                0
            }
        } else {
            0
        };

    let names: &[&str] = if n_ch == 3 {
        &["R", "G", "B"]
    } else {
        &["Mono"]
    };
    let weight_stats = names
        .iter()
        .zip(&accumulators)
        .map(|(&name, acc)| (name, weight_statistics(&acc.den)))
        .collect();
    let (image_0to1, weight_map) = if n_ch == 1 {
        let acc = accumulators.remove(0);
        (acc.num.into_dyn(), acc.den.into_dyn())
    } else {
        (
            Array3::from_shape_fn((h, w, 3), |(y, x, c)| accumulators[c].num[(y, x)]).into_dyn(),
            Array3::from_shape_fn((h, w, 3), |(y, x, c)| accumulators[c].den[(y, x)]).into_dyn(),
        )
    };
    let n_inc = dataset.included.iter().filter(|&&b| b).count().max(1);
    let keep_pct = options
        .keep_frac
        .map_or_else(
            || 100.0 * selected.len().min(n_inc) as f64 / n_inc as f64,
            |fraction| 100.0 * fraction.clamp(0.01, 1.0),
        )
        .round_ties_even() as u8;
    let fwhm = measure_empirical_fwhm(
        image_0to1.view(),
        Some(weight_map.view()),
        FwhmOptions {
            scale,
            kernel: match options.kernel {
                DrizzleKernel::Gaussian => FwhmKernel::Gaussian,
                DrizzleKernel::Square => FwhmKernel::Square,
            },
            param: options.param,
            prefer_limb: false,
        },
    )?;
    report(100, "Drizzle 重建完成");
    Ok(DrizzleResult {
        image_0to1,
        weight_map,
        weight_stats,
        est_fwhm_px: fwhm.width_px,
        est_fwhm_method: fwhm.method.as_str(),
        est_fwhm_detail: fwhm.detail,
        used_frames: selected.len(),
        scale,
        out_size: h.max(w),
        kernel: options.kernel,
        param: options.param,
        is_color: n_ch == 3,
        out_h: h,
        out_w: w,
        transit_detail_frames,
        keep_pct,
    })
}

fn rotation_angles(
    dataset: &ExtractedDataset,
    selected: &[usize],
    options: &DrizzleOptions,
) -> CoreResult<Vec<f64>> {
    let (mut first, mut last) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&ts, &included) in dataset.timestamps_sec.iter().zip(&dataset.included) {
        if included {
            first = first.min(ts);
            last = last.max(ts);
        }
    }
    let midpoint = if first <= last {
        0.5 * (first + last)
    } else {
        0.0
    };
    let rate = options.derot_rate_deg_per_min / 60.0;
    let angles: Vec<_> = selected
        .iter()
        .map(|&k| -rate * (dataset.timestamps_sec[k] - midpoint) + options.epoch_offset_deg)
        .collect();
    if angles.iter().any(|angle| !angle.is_finite()) {
        return Err(CoreError::invalid_data("nonfinite Drizzle rotation angle"));
    }
    Ok(angles)
}

fn weight_statistics(weights: &Array2<f32>) -> WeightStats {
    let (h, w) = weights.dim();
    let my = (h / 8).max(4);
    let mx = (w / 8).max(4);
    let center = weights.slice(s![my..h - my, mx..w - mx]);
    let mut min = f32::INFINITY;
    let mut sum = 0.0;
    let mut zeros = 0;
    for &weight in &center {
        min = min.min(weight);
        sum += f64::from(weight);
        zeros += usize::from(weight <= COVERAGE_MIN);
    }
    let mean = sum / center.len() as f64;
    let variance = center
        .iter()
        .map(|&weight| (f64::from(weight) - mean).powi(2))
        .sum::<f64>()
        / center.len() as f64;
    WeightStats {
        min,
        mean: mean as f32,
        cv: variance.sqrt() / mean.max(1e-9),
        zeros,
    }
}

fn smooth_transit_chroma(
    channels: &mut [Accumulator],
    scale: f64,
    cancel: Option<&CancelFlag>,
) -> CoreResult<()> {
    let (h, w) = channels[1].num.dim();
    let peak = channels[1]
        .num
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    if !peak.is_finite() || peak <= 1e-8 {
        return Ok(());
    }
    let threshold = (0.025 * f64::from(peak)) as f32;
    let sigma = 2.0 * scale / 2.35482;
    let radius = (3.0 * sigma).ceil() as usize;
    let (mut first_y, mut last_y, mut first_x, mut last_x) = (h, 0, w, 0);
    for ((y, x), &value) in channels[1].num.indexed_iter() {
        if value > threshold {
            first_y = first_y.min(y);
            last_y = last_y.max(y);
            first_x = first_x.min(x);
            last_x = last_x.max(x);
        }
    }
    let ys = first_y.saturating_sub(radius)..last_y.saturating_add(radius).saturating_add(1).min(h);
    let xs = first_x.saturating_sub(radius)..last_x.saturating_add(radius).saturating_add(1).min(w);
    let shape = (ys.len(), xs.len());
    let covered = Array2::from_shape_fn(shape, |(y, x)| {
        channels
            .iter()
            .all(|acc| acc.den[(ys.start + y, xs.start + x)] > COVERAGE_MIN)
    });
    let mut taps: Vec<_> = (-(radius as isize)..=radius as isize)
        .map(|step| (-0.5 * (step as f64 / sigma).powi(2)).exp())
        .collect();
    let sum = taps.iter().sum::<f64>();
    taps.iter_mut().for_each(|tap| *tap /= sum);
    let smoothed = channels
        .iter()
        .map(|acc| {
            let crop = acc.num.slice(s![ys.clone(), xs.clone()]);
            let samples = Array2::from_shape_fn(shape, |index| {
                if covered[index] {
                    f64::from(crop[index])
                } else {
                    0.0
                }
            });
            blur_edge_padded(&samples, &taps, cancel)
        })
        .collect::<CoreResult<Vec<_>>>()?;
    let (red, rest) = channels.split_at_mut(1);
    let (green, blue) = rest.split_at_mut(1);
    for (c, acc) in [(0, &mut red[0]), (2, &mut blue[0])] {
        for ((y, x), &valid) in covered.indexed_iter() {
            if valid {
                let guide = smoothed[1][(y, x)];
                let strength = ((guide - threshold) / (0.08 * peak)).clamp(0.0, 1.0);
                let ratio = smoothed[c][(y, x)] / guide.max(threshold);
                let sample = (ys.start + y, xs.start + x);
                acc.num[sample] += strength * (green[0].num[sample] * ratio - acc.num[sample]);
            }
        }
    }
    Ok(())
}

fn blur_edge_padded(
    image: &Array2<f64>,
    taps: &[f64],
    cancel: Option<&CancelFlag>,
) -> CoreResult<Array2<f32>> {
    let (h, w) = image.dim();
    let radius = taps.len() / 2;
    let blurred = |position: usize, size: usize, sample: &dyn Fn(usize) -> f64| {
        taps.iter()
            .enumerate()
            .map(|(tap, &weight)| {
                weight
                    * sample(
                        position
                            .saturating_add(tap)
                            .saturating_sub(radius)
                            .min(size - 1),
                    )
            })
            .sum::<f64>()
    };
    let mut vertical = Array2::zeros((h, w));
    let mut output = Array2::zeros((h, w));
    for y in 0..h {
        if y % 32 == 0 {
            cancel_if_requested(cancel)?;
        }
        for x in 0..w {
            vertical[(y, x)] = blurred(y, h, &|source| image[(source, x)]);
        }
    }
    for y in 0..h {
        if y % 32 == 0 {
            cancel_if_requested(cancel)?;
        }
        for x in 0..w {
            output[(y, x)] = blurred(x, w, &|source| vertical[(y, source)]) as f32;
        }
    }
    Ok(output)
}

struct DetailStack {
    layers: BTreeMap<usize, usize>,
    projected: BTreeSet<usize>,
    accumulators: [Accumulator; 2],
    pad_y: usize,
    pad_x: usize,
}

impl DetailStack {
    fn new(
        selected: &[usize],
        quality: &[f64],
        scale: f64,
        crop: (usize, usize),
        out: (usize, usize),
    ) -> Option<Self> {
        let mut candidates: Vec<_> = selected
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if candidates.len() < 3 {
            return None;
        }
        candidates.sort_by(|&a, &b| quality[b].total_cmp(&quality[a]));
        let layers = candidates
            .into_iter()
            .take(6)
            .enumerate()
            .map(|(i, k)| (k, i.min(1)))
            .collect();
        let pad = |out: usize, crop: usize| {
            out.saturating_sub((scale * crop.min(224) as f64).round_ties_even().max(2.0) as usize)
                / 2
        };
        let (pad_y, pad_x) = (pad(out.0, crop.0), pad(out.1, crop.1));
        let shape = (out.0 - 2 * pad_y, out.1 - 2 * pad_x);
        Some(Self {
            layers,
            projected: BTreeSet::new(),
            accumulators: std::array::from_fn(|_| Accumulator::new(shape)),
            pad_y,
            pad_x,
        })
    }

    fn project(
        &mut self,
        frame: usize,
        samples: Samples<'_>,
        projection: &Projection<'_>,
        scale: f64,
        cancel: Option<&CancelFlag>,
    ) -> CoreResult<()> {
        let Some(&layer) = self.layers.get(&frame) else {
            return Ok(());
        };
        let footprint = Footprint {
            kernel: DrizzleKernel::Gaussian,
            width: 0.40 * scale,
        };
        let (y, x);
        let projection = if projection.rotation.is_some() {
            Projection {
                footprint,
                ..*projection
            }
        } else {
            y = projection
                .y
                .iter()
                .map(|v| v - self.pad_y as f64)
                .collect::<Vec<_>>();
            x = projection
                .x
                .iter()
                .map(|v| v - self.pad_x as f64)
                .collect::<Vec<_>>();
            Projection {
                y: &y,
                x: &x,
                rotation: None,
                footprint,
            }
        };
        if splat(
            &mut self.accumulators[layer],
            Samples {
                frame_weight: 1.0,
                ..samples
            },
            &projection,
            cancel,
        )? {
            self.projected.insert(frame);
        }
        Ok(())
    }

    fn blend(
        &self,
        channels: &mut [Accumulator],
        scale: f64,
        raw_max: f64,
        cancel: Option<&CancelFlag>,
    ) -> CoreResult<bool> {
        let (h, w) = self.accumulators[0].num.dim();
        let ys = self.pad_y..self.pad_y + h;
        let xs = self.pad_x..self.pad_x + w;
        let base = channels[usize::from(channels.len() == 3)]
            .num
            .slice(s![ys.clone(), xs.clone()])
            .mapv(f64::from);
        let Some(ratio) = self.detail_ratio(&base, scale, raw_max, cancel)? else {
            return Ok(false);
        };
        for acc in channels {
            ndarray::Zip::from(acc.num.slice_mut(s![ys.clone(), xs.clone()]))
                .and(&ratio)
                .for_each(|image, &ratio| *image = (f64::from(*image) * ratio) as f32);
        }
        Ok(true)
    }

    fn detail_ratio(
        &self,
        base: &Array2<f64>,
        scale: f64,
        raw_max: f64,
        cancel: Option<&CancelFlag>,
    ) -> CoreResult<Option<Array2<f64>>> {
        let (h, w) = base.dim();
        if h.min(w) < 2 {
            return Ok(None);
        }
        let [anchor, support] = &self.accumulators;
        let observe = |num: &Array2<f32>, den: &Array2<f32>| {
            let mean = den.iter().map(|&weight| f64::from(weight)).sum::<f64>() / den.len() as f64;
            let normalizer = mean.max(1e-12) as f32;
            let relative = den.mapv(|weight| weight / normalizer);
            let plane = Array2::from_shape_fn((h, w), |index| {
                if relative[index] > 0.12 {
                    f64::from(num[index] / den[index]) / raw_max
                } else {
                    base[index]
                }
            });
            (
                plane,
                relative.mapv(|weight| ((weight - 0.12) / 0.50).clamp(0.0, 1.0)),
            )
        };
        let (lucky, lucky_weight) =
            observe(&(&anchor.num + &support.num), &(&anchor.den + &support.den));
        let (anchor, anchor_weight) = observe(&anchor.num, &anchor.den);
        let (support, support_weight) = observe(&support.num, &support.den);
        let coverage = (anchor_weight * support_weight * lucky_weight).mapv(f64::from);
        if !coverage.iter().any(|&value| value > 0.0) {
            return Ok(None);
        }

        let decay = Array2::from_shape_fn((h, w), |(y, x)| {
            let freq = |index: usize, n: usize| index.min(n - index) as f64 / n as f64;
            -2.0 * (std::f64::consts::PI * scale).powi(2)
                * (freq(y, h).powi(2) + freq(x, w).powi(2))
        });
        let filter =
            |data: &Array2<f64>, response: &dyn Fn(f64) -> f64| -> CoreResult<Array2<f64>> {
                cancel_if_requested(cancel)?;
                let mut spectrum: Vec<_> = data.iter().map(|&x| Complex64::new(x, 0.0)).collect();
                fft2_forward(&mut spectrum, h, w);
                for (coefficient, &decay) in spectrum.iter_mut().zip(&decay) {
                    *coefficient *= response(decay);
                }
                fft2_inverse_normalized(&mut spectrum, h, w);
                Array2::from_shape_vec((h, w), spectrum.into_iter().map(|x| x.re).collect())
                    .map_err(|err| CoreError::invalid_data(err.to_string()))
            };
        let luminance = filter(base, &|d| (0.95_f64.powi(2) * d).exp())?;
        let peak = luminance.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if peak <= 1e-8 {
            return Ok(None);
        }
        let power = Array2::from_shape_fn((h, w), |(y, x)| {
            let (top, bottom) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let (left, right) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let gy = (luminance[(bottom, x)] - luminance[(top, x)]) * scale / (bottom - top) as f64;
            let gx = (luminance[(y, right)] - luminance[(y, left)]) * scale / (right - left) as f64;
            (gx * gx + gy * gy) / luminance[(y, x)].max(0.095 * peak).powi(2)
        });
        let mut edge = filter(&power, &|d| (0.55_f64.powi(2) * d).exp())?;
        edge.mapv_inplace(|value| ((value.max(0.0).sqrt() - 0.055) / 0.07).clamp(0.0, 1.0));
        if !edge
            .iter()
            .zip(&coverage)
            .any(|(&edge, &coverage)| edge * coverage > 0.0)
        {
            return Ok(None);
        }

        let band = |d: f64| (0.82_f64.powi(2) * d).exp() - (9.0 * d).exp();
        let window = |d: f64| (2.25 * d).exp();
        let base_detail = filter(base, &band)?;
        let lucky_detail = filter(&lucky, &band)?;
        let anchor_detail = filter(&anchor, &band)?;
        let support_detail = filter(&support, &band)?;
        let shared = filter(&(&anchor_detail * &support_detail), &window)?;
        let disagreement = filter(&(&anchor_detail - &support_detail).mapv(|v| v * v), &window)?;
        let delta = Array2::from_shape_fn((h, w), |index @ (y, x)| {
            let shared = shared[index].max(0.0);
            let trust = shared / (shared + 0.70 * disagreement[index].max(0.0)).max(1e-12);
            let correction = trust
                * (lucky_detail[index] - base_detail[index]
                    + trust * (anchor_detail[index] - lucky_detail[index]));
            let foreground = ((luminance[index] / peak - 0.025) / 0.085).clamp(0.0, 1.0);
            let distance = x.min(w - 1 - x).min(y.min(h - 1 - y)) as f64;
            let aperture = (distance / (4.0 * scale).max(1.0)).clamp(0.0, 1.0);
            correction * coverage[index] * foreground * edge[index] * aperture
        });
        if !delta.iter().any(|value| value.abs() > 1e-8 * peak) {
            return Ok(None);
        }
        Ok(Some(Array2::from_shape_fn((h, w), |index| {
            (1.0 + delta[index] / base[index].max(0.02 * peak)).max(0.0)
        })))
    }
}

/// Multi-AP lunar/solar reconstruction using a shared sampling plan.
pub fn run_lunar_drizzle(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    selected: &[usize],
    plan: &LunarSamplingPlan,
    options: &DrizzleOptions,
) -> CoreResult<DrizzleResult> {
    alignment
        .lunar_ap
        .as_ref()
        .ok_or_else(|| CoreError::invalid_data("missing lunar AP registration"))?;
    let expected_key = lunar_sampling_key(
        dataset,
        alignment,
        selected,
        plan.is_color,
        plan.bayer_pattern,
        options.scale,
        &LunarSamplingOptions {
            keep_frac: options.keep_frac,
            use_quality_weights: options.use_quality_weights,
            use_rgb_align: options.use_rgb_align,
            derot_rate_deg_per_min: options.derot_rate_deg_per_min,
            epoch_offset_deg: options.epoch_offset_deg,
            cancel_flag: options.cancel_flag.clone(),
        },
    );
    if plan.key != expected_key {
        return Err(CoreError::invalid_data(
            "月面选帧方案已失效，请按当前帧和设置重新生成",
        ));
    }
    let (out_h, out_w) = options
        .out_hw
        .unwrap_or((options.out_size, options.out_size));
    if out_h == 0 || out_w == 0 || plan.aps.is_empty() {
        return Err(CoreError::invalid_data(
            "invalid lunar Drizzle output or AP set",
        ));
    }
    let rgb_input = dataset.rgb_crops.is_some();
    let color_output = plan.is_color || rgb_input;
    let channels = if color_output { 3 } else { 1 };
    let (crop_h, crop_w) = (dataset.crop_h, dataset.crop_w);
    let out_center = [out_w as f64 / 2.0, out_h as f64 / 2.0];
    let scale = options.scale;
    let channel_steps = (0..channels)
        .map(|channel| scale / plan.channel_scales[channel])
        .collect::<Vec<_>>();
    let ap_size = plan.ap_size;
    let hann_axis = (0..ap_size)
        .map(|index| {
            (std::f64::consts::PI * (index as f64 + 0.5) / ap_size as f64)
                .sin()
                .powi(2)
        })
        .collect::<Vec<_>>();
    let mut hann = Array2::<f32>::zeros((ap_size, ap_size));
    for y in 0..ap_size {
        for x in 0..ap_size {
            hann[(y, x)] = (hann_axis[y] * hann_axis[x]).max(0.02) as f32;
        }
    }
    let cfa = bayer_channel_slices(plan.bayer_pattern);
    let sites: [Vec<(usize, usize)>; 3] = if plan.is_color {
        [vec![cfa.red], vec![cfa.green1, cfa.green2], vec![cfa.blue]]
    } else {
        [vec![(0, 0)], vec![(0, 0)], vec![(0, 0)]]
    };
    let stride = if plan.is_color { 2 } else { 1 };
    let mut accumulators: Vec<_> = (0..channels)
        .map(|_| Accumulator::new((out_h, out_w)))
        .collect();
    let mut used_frames = HashSet::new();
    let cancel = options.cancel_flag.as_deref();
    let report = |percent: u8, message: &str| {
        if let Some(progress) = options.progress_cb.as_deref() {
            progress(percent, message);
        }
    };
    report(
        8,
        &format!(
            "月面多点 AP Drizzle ({} 个 AP，局部保留 {}%)...",
            plan.aps.len(),
            (options.keep_frac.unwrap_or(1.0).clamp(0.01, 1.0) * 100.0).round_ties_even()
        ),
    );
    let step = (plan.aps.len().max(1) / 30).max(1);
    for (ap_index, ap) in plan.aps.iter().enumerate() {
        cancel_if_requested(cancel)?;
        if ap.indices.is_empty() {
            continue;
        }
        let [ap_x, ap_y] = ap.offset_xy;
        for (local_frame, &frame_index) in ap.indices.iter().enumerate() {
            if frame_index >= dataset.len() {
                return Err(CoreError::invalid_data(
                    "lunar AP frame index is outside dataset",
                ));
            }
            let flux = if options.use_flux_norm {
                alignment.alphas[frame_index].max(1e-3)
            } else {
                1.0
            };
            let frame_weight = ap.weights[local_frame];
            let [center_x, center_y] = [
                ap.centers_xy[(local_frame, 0)],
                ap.centers_xy[(local_frame, 1)],
            ];
            let px0 = ap.origins_xy[(local_frame, 0)];
            let py0 = ap.origins_xy[(local_frame, 1)];
            let x0 = px0.max(0) as usize;
            let x1 = (px0 + ap_size as i32).min(crop_w as i32).max(0) as usize;
            let y0 = py0.max(0) as usize;
            let y1 = (py0 + ap_size as i32).min(crop_h as i32).max(0) as usize;
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let lx0 = x0 as i32 - px0;
            let lx1 = x1 as i32 - px0;
            let ly0 = y0 as i32 - py0;
            let ly1 = y1 as i32 - py0;
            let raw_x = (lx0..lx1)
                .map(|offset| f64::from(px0 + offset))
                .collect::<Vec<_>>();
            let raw_y = (ly0..ly1)
                .map(|offset| f64::from(py0 + offset))
                .collect::<Vec<_>>();
            let x_input = raw_x
                .iter()
                .map(|x| (ap_x + (x - center_x)) * scale)
                .collect::<Vec<_>>();
            let y_input = raw_y
                .iter()
                .map(|y| (ap_y + (y - center_y)) * scale)
                .collect::<Vec<_>>();
            let hann_patch = hann
                .slice(s![ly0 as usize..ly1 as usize, lx0 as usize..lx1 as usize])
                .to_owned();
            let mut frame_used = false;
            for channel in 0..channels {
                let channel_step = channel_steps[channel];
                let step_delta = scale - channel_step;
                let [offset_x, offset_y] = [
                    plan.channel_offsets_xy[(channel, frame_index, 0)],
                    plan.channel_offsets_xy[(channel, frame_index, 1)],
                ];
                let shift_x = offset_x * channel_step;
                let shift_y = offset_y * channel_step;
                let x_coordinates = x_input
                    .iter()
                    .zip(&raw_x)
                    .map(|(input, raw)| input - (shift_x + step_delta * raw))
                    .collect::<Vec<_>>();
                let y_coordinates = y_input
                    .iter()
                    .zip(&raw_y)
                    .map(|(input, raw)| input - (shift_y + step_delta * raw))
                    .collect::<Vec<_>>();
                let plane = if let Some(rgb) = &dataset.rgb_crops {
                    rgb.channel_view(frame_index, channel)?
                } else {
                    let MonoStack::F32(crops) = &dataset.crops;
                    crops.frame(frame_index)?
                };
                let patch = plane.slice(s![y0..y1, x0..x1]).to_owned();
                for &(site_y, site_x) in &sites[channel] {
                    let local_x = (site_x..x_coordinates.len())
                        .step_by(stride)
                        .collect::<Vec<_>>();
                    let local_y = (site_y..y_coordinates.len())
                        .step_by(stride)
                        .collect::<Vec<_>>();
                    if local_x.is_empty() || local_y.is_empty() {
                        continue;
                    }
                    let x = local_x
                        .iter()
                        .map(|index| {
                            if plan.has_rotation {
                                x_coordinates[*index]
                            } else {
                                x_coordinates[*index] + out_center[0]
                            }
                        })
                        .collect::<Vec<_>>();
                    let y = local_y
                        .iter()
                        .map(|index| {
                            if plan.has_rotation {
                                y_coordinates[*index]
                            } else {
                                y_coordinates[*index] + out_center[1]
                            }
                        })
                        .collect::<Vec<_>>();
                    let values = patch.slice(s![site_y..;stride, site_x..;stride]);
                    let weights = hann_patch.slice(s![site_y..;stride, site_x..;stride]);
                    if values.dim() != (y.len(), x.len()) {
                        return Err(CoreError::invalid_data(
                            "lunar AP sample and coordinate shapes differ",
                        ));
                    }
                    let samples = Samples {
                        plane: values,
                        mask: None,
                        sample_weights: Some(weights),
                        background: 0.0,
                        alpha: flux,
                        frame_weight,
                    };
                    let footprint = Footprint {
                        kernel: options.kernel,
                        width: channel_step * options.param,
                    };
                    let projection = Projection {
                        y: &y,
                        x: &x,
                        rotation: plan
                            .has_rotation
                            .then(|| Rotation::new(plan.angles_deg[frame_index])),
                        footprint,
                    };
                    frame_used |= splat(&mut accumulators[channel], samples, &projection, cancel)?;
                }
            }
            if frame_used {
                used_frames.insert(frame_index);
            }
        }
        if (ap_index + 1) % step == 0 || ap_index + 1 == plan.aps.len() {
            report(
                12 + (80 * (ap_index + 1) / plan.aps.len()) as u8,
                &format!(
                    "月面 AP 重建进度 {} / {} 区块...",
                    ap_index + 1,
                    plan.aps.len()
                ),
            );
        }
    }
    if !accumulators
        .iter()
        .any(|accumulator| accumulator.den.iter().any(|weight| *weight > COVERAGE_MIN))
    {
        return Err(CoreError::invalid_data(
            "月面 Drizzle 没有有效覆盖，请检查帧选择、配准和输出画幅",
        ));
    }
    let raw_max = dataset.raw_max.max(1e-6);
    for accumulator in &mut accumulators {
        ndarray::Zip::from(&mut accumulator.num)
            .and(&accumulator.den)
            .for_each(|number, &weight| {
                *number = if weight > COVERAGE_MIN {
                    (*number / weight) / raw_max as f32
                } else {
                    0.0
                };
            });
    }
    let names: &[&str] = if color_output {
        &["R", "G", "B"]
    } else {
        &["Mono"]
    };
    let weight_stats = names
        .iter()
        .zip(&accumulators)
        .map(|(&name, accumulator)| (name, weight_statistics(&accumulator.den)))
        .collect();
    let (image_0to1, weight_map) = if color_output {
        (
            Array3::from_shape_fn((out_h, out_w, 3), |(y, x, channel)| {
                accumulators[channel].num[(y, x)]
            })
            .into_dyn(),
            Array3::from_shape_fn((out_h, out_w, 3), |(y, x, channel)| {
                accumulators[channel].den[(y, x)]
            })
            .into_dyn(),
        )
    } else {
        let accumulator = accumulators.remove(0);
        (accumulator.num.into_dyn(), accumulator.den.into_dyn())
    };
    let fwhm = measure_empirical_fwhm(
        image_0to1.view(),
        Some(weight_map.view()),
        FwhmOptions {
            scale,
            kernel: match options.kernel {
                DrizzleKernel::Gaussian => FwhmKernel::Gaussian,
                DrizzleKernel::Square => FwhmKernel::Square,
            },
            param: options.param,
            prefer_limb: true,
        },
    )?;
    let keep_pct = options
        .keep_frac
        .unwrap_or(1.0)
        .clamp(0.01, 1.0)
        .mul_add(100.0, 0.0)
        .round_ties_even() as u8;
    report(
        100,
        &format!(
            "月面多点 AP Drizzle 完成 ({})，{}",
            plan.aps.len(),
            fwhm.detail
        ),
    );
    Ok(DrizzleResult {
        image_0to1,
        weight_map,
        weight_stats,
        est_fwhm_px: fwhm.width_px,
        est_fwhm_method: fwhm.method.as_str(),
        est_fwhm_detail: fwhm.detail,
        used_frames: used_frames.len(),
        scale,
        out_size: out_h.max(out_w),
        kernel: options.kernel,
        param: options.param,
        is_color: color_output,
        out_h,
        out_w,
        transit_detail_frames: 0,
        keep_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BayerPattern, LunarAPData, Tensor3, Tensor4};

    fn fixture(n: usize, crop: (usize, usize)) -> (ExtractedDataset, AlignmentResult) {
        let (h, w) = crop;
        let center = [w as f64 / 2.0, h as f64 / 2.0];
        (
            ExtractedDataset {
                source_path: "synthetic".into(),
                mode: TargetMode::Planet,
                is_color: false,
                bayer_pattern: BayerPattern::Rggb,
                crop_size: h.max(w),
                raw_max: 1.0,
                frame_names: Vec::new(),
                crops: MonoStack::F32(Tensor3::zeros(n, h, w).unwrap()),
                rgb_crops: None,
                origins: vec![[0; 2]; n],
                centroids: vec![center; n],
                timestamps_sec: (0..n).map(|k| k as f64 * 30.0).collect(),
                fluxes: Vec::new(),
                peaks: Vec::new(),
                sharp_raw: Vec::new(),
                sharp_norm: Vec::new(),
                lap_norm: Vec::new(),
                included: vec![true; n],
                exclude_reasons: Vec::new(),
                bg_vals: vec![vec![0.0]; n],
                static_masks: None,
                static_centers: Vec::new(),
                sensor_width: w,
                sensor_height: h,
                crop_h: h,
                crop_w: w,
                rgb_bg_vals: None,
            },
            AlignmentResult {
                shifts_xy: vec![center; n],
                alphas: vec![1.0; n],
                q_sharp: Vec::new(),
                nrmse: Vec::new(),
                quality_score: vec![0.0; n],
                rgb_offsets_2x: [[0.0; 2]; 3],
                rgb_scales: [1.0; 3],
                reference_model: Array3::zeros((0, 0, 0)),
                lunar_ap: None,
            },
        )
    }

    fn plane(dataset: &mut ExtractedDataset, frame: usize, samples: impl Fn(usize, usize) -> f32) {
        let MonoStack::F32(crops) = &mut dataset.crops;
        for ((y, x), value) in crops.frame_mut(frame).unwrap().indexed_iter_mut() {
            *value = samples(y, x);
        }
    }

    fn options() -> DrizzleOptions {
        DrizzleOptions {
            out_hw: Some((24, 28)),
            scale: 1.0,
            ..DrizzleOptions::default()
        }
    }

    fn near(actual: f32, expected: f64, tolerance: f64) {
        assert!(
            (f64::from(actual) - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn rotated_square_uses_exact_overlap() {
        let (mut dataset, alignment) = fixture(1, (24, 28));
        plane(&mut dataset, 0, |_, _| 0.4);
        let mut mask = Tensor3::zeros(1, 24, 28).unwrap();
        mask.frame_mut(0).unwrap()[(12, 14)] = 1;
        dataset.static_masks = Some(mask);
        let result = run_drizzle(
            &dataset,
            &alignment,
            &[0],
            &DrizzleOptions {
                kernel: DrizzleKernel::Square,
                param: 1.0,
                epoch_offset_deg: 45.0,
                ..options()
            },
        )
        .unwrap();
        near(result.weight_map.sum(), 1.0, 1e-6);
        near(
            result.weight_map[[12, 14]],
            2.0 * 2.0_f64.sqrt() - 2.0,
            1e-6,
        );
        near(
            result.weight_map[[12, 15]],
            (1.0 / 2.0_f64.sqrt() - 0.5).powi(2),
            1e-6,
        );
        for (&image, &weight) in result.image_0to1.iter().zip(&result.weight_map) {
            near(image, if weight > COVERAGE_MIN { 0.4 } else { 0.0 }, 1e-6);
        }
    }

    #[test]
    fn gaussian_support_matches_near_zero_rotation() {
        let (mut dataset, mut alignment) = fixture(1, (24, 28));
        let mut mask = Tensor3::zeros(1, 24, 28).unwrap();
        mask.frame_mut(0).unwrap()[(14, 11)] = 1;
        dataset.static_masks = Some(mask);
        alignment.shifts_xy[0] = [14.23, 11.73];
        let mut options = DrizzleOptions {
            param: 0.45,
            ..options()
        };
        let direct = run_drizzle(&dataset, &alignment, &[0], &options).unwrap();
        options.epoch_offset_deg = 0.0002;
        let rotated = run_drizzle(&dataset, &alignment, &[0], &options).unwrap();
        for (&a, &b) in direct.weight_map.iter().zip(&rotated.weight_map) {
            near(a, f64::from(b), 1e-4);
        }
    }

    #[test]
    fn mono_preserves_quality_and_flux_normalization() {
        let (mut dataset, mut alignment) = fixture(3, (24, 28));
        dataset.raw_max = 100.0;
        dataset.bg_vals = vec![vec![3.0], vec![7.0], vec![0.0]];
        plane(&mut dataset, 0, |_, _| 23.0);
        plane(&mut dataset, 1, |_, _| 25.0);
        alignment.alphas = vec![2.0, 0.5, 1.0];
        alignment.quality_score = vec![-4.0, 4.0, 0.0];
        let mut options = DrizzleOptions {
            kernel: DrizzleKernel::Square,
            param: 0.5,
            use_quality_weights: true,
            ..options()
        };
        for epoch in [0.0, 27.0] {
            options.epoch_offset_deg = epoch;
            let result = run_drizzle(&dataset, &alignment, &[1, 0], &options).unwrap();
            assert_eq!(result.image_0to1.shape(), &[24, 28]);
            assert_eq!(
                (result.out_size, result.used_frames, result.keep_pct),
                (28, 2, 67)
            );
            assert_eq!(
                result.weight_stats.keys().collect::<Vec<_>>(),
                vec![&"Mono"]
            );
            near(result.weight_map[[12, 14]], 0.25 * (0.4 + 1.8), 1e-6);
            near(
                result.image_0to1[[12, 14]],
                (0.4 * 10.0 + 1.8 * 36.0) / 2.2 / 100.0,
                1e-6,
            );
        }
    }

    #[test]
    fn parallel_rgb_channels_preserve_sequential_accumulation_order() {
        use rayon::ThreadPoolBuilder;

        let n = 20;
        let (mut dataset, mut alignment) = fixture(n, (24, 28));
        dataset.is_color = true;
        dataset.bg_vals = vec![vec![0.0; 4]; n];
        for frame in 0..n {
            plane(&mut dataset, frame, |y, x| {
                ((y * 29 + x * 17 + frame * 13) % 251) as f32 * 0.01
            });
        }
        for (frame, shift) in alignment.shifts_xy.iter_mut().enumerate() {
            shift[0] += (frame % 5) as f64 * 0.11;
            shift[1] += (frame % 7) as f64 * 0.07;
        }
        alignment.alphas = (0..n).map(|frame| 0.9 + frame as f64 * 0.01).collect();
        let selected = (0..n).collect::<Vec<_>>();
        let options = DrizzleOptions {
            use_rgb_align: false,
            ..options()
        };
        let parallel = run_drizzle(&dataset, &alignment, &selected, &options).unwrap();
        let single_thread = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| run_drizzle(&dataset, &alignment, &selected, &options).unwrap());
        assert_eq!(parallel.image_0to1, single_thread.image_0to1);
        assert_eq!(parallel.weight_map, single_thread.weight_map);
    }

    #[test]
    fn derotation_uses_included_timestamp_midpoint_and_forward_rate_sign() {
        let (mut dataset, mut alignment) = fixture(4, (24, 28));
        dataset.included[3] = false;
        dataset.timestamps_sec[3] = 390.0;
        alignment.shifts_xy[0] = [13.2, 11.7];
        let mut mask = Tensor3::zeros(4, 24, 28).unwrap();
        mask.frame_mut(0).unwrap()[(11, 16)] = 1;
        dataset.static_masks = Some(mask);
        let timed = run_drizzle(
            &dataset,
            &alignment,
            &[0],
            &DrizzleOptions {
                derot_rate_deg_per_min: 18.0,
                epoch_offset_deg: 3.0,
                ..options()
            },
        )
        .unwrap();
        let single = run_drizzle(
            &dataset,
            &alignment,
            &[0],
            &DrizzleOptions {
                epoch_offset_deg: 12.0,
                ..options()
            },
        )
        .unwrap();
        assert_eq!(timed, single);
    }

    #[test]
    fn bayer_inverts_sensor_shift_and_magnification_before_rotation() {
        let (mut dataset, mut alignment) = fixture(1, (24, 28));
        dataset.is_color = true;
        dataset.bayer_pattern = BayerPattern::Grbg;
        dataset.bg_vals[0] = vec![0.0; 4];
        dataset.origins[0] = [28, 16];
        dataset.sensor_width = 88;
        dataset.sensor_height = 64;
        alignment.shifts_xy[0] = [42.2, 27.8];
        alignment.rgb_offsets_2x = [[1.2, -0.5], [5.0, 5.0], [-0.9, 0.6]];
        alignment.rgb_scales = [1.06, 1.2, 0.94];
        let points = [(10, 13), (12, 14), (13, 14)];
        plane(&mut dataset, 0, |y, x| f32::from(points.contains(&(y, x))));
        for (epoch, enabled) in [(0.0, true), (17.0, true), (17.0, false)] {
            let result = run_drizzle(
                &dataset,
                &alignment,
                &[0],
                &DrizzleOptions {
                    scale: 2.0,
                    out_hw: Some((48, 56)),
                    param: 0.55,
                    epoch_offset_deg: epoch,
                    use_rgb_align: enabled,
                    ..options()
                },
            )
            .unwrap();
            assert_eq!(result.image_0to1.shape(), &[48, 56, 3]);
            let (sin, cos) = epoch.to_radians().sin_cos();
            for (channel, &(py, px)) in points.iter().enumerate() {
                let (magnification, [dx, dy]) = if enabled && channel != 1 {
                    (
                        alignment.rgb_scales[channel],
                        alignment.rgb_offsets_2x[channel],
                    )
                } else {
                    (1.0, [0.0; 2])
                };
                let x = 2.0 * (44.0 + (px as f64 + 28.0 - 44.0 - dx / 2.0) / magnification - 42.2);
                let y = 2.0 * (32.0 + (py as f64 + 16.0 - 32.0 - dy / 2.0) / magnification - 27.8);
                let ox = 28.0 + cos * x - sin * y;
                let oy = 24.0 + sin * x + cos * y;
                let sigma = 1.1 / magnification;
                for y in 0..48 {
                    for x in 0..56 {
                        let dx = (x as f64 - ox) / sigma;
                        let dy = (y as f64 - oy) / sigma;
                        let expected = if dx.abs().max(dy.abs()) <= 2.5 {
                            (-0.5 * (dx * dx + dy * dy)).exp()
                        } else {
                            0.0
                        };
                        let index = [y, x, channel];
                        near(
                            result.image_0to1[index] * result.weight_map[index],
                            expected,
                            2e-6,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rgb_maintains_full_resolution_and_channel_backgrounds() {
        let (mut dataset, mut alignment) = fixture(1, (24, 28));
        dataset.is_color = true;
        dataset.raw_max = 10.0;
        let mut rgb = Tensor4::zeros(1, 3, 24, 28).unwrap();
        for c in 0..3 {
            rgb.set_channel_f64(0, c, &vec![2.0 * (c + 1) as f64; 24 * 28])
                .unwrap();
        }
        dataset.rgb_crops = Some(rgb);
        dataset.rgb_bg_vals = Some(vec![[0.0, 1.0, 2.0]]);
        alignment.rgb_offsets_2x = [[2.0; 2]; 3];
        alignment.rgb_scales = [1.04, 1.0, 0.96];
        let result = run_drizzle(
            &dataset,
            &alignment,
            &[0],
            &DrizzleOptions {
                kernel: DrizzleKernel::Square,
                param: 0.6,
                ..options()
            },
        )
        .unwrap();
        for (c, value) in [0.2, 0.3, 0.4].into_iter().enumerate() {
            near(result.image_0to1[[12, 14, c]], value, 1e-6);
            near(result.weight_map[[12, 14, c]], 0.36, 1e-6);
        }
    }

    #[test]
    fn transit_detail_changes_luminance_and_keeps_sampling_coverage() {
        let (mut dataset, mut alignment) = fixture(9, (64, 64));
        dataset.mode = TargetMode::Transit;
        for (k, quality) in alignment.quality_score.iter_mut().enumerate() {
            *quality = -(k as f64);
            let width: f64 = if k < 6 { 1.2 } else { 3.5 };
            plane(&mut dataset, k, |y, x| {
                let y = y as f64 - 32.0;
                let x = x as f64 - 32.0;
                (0.8 * (-0.5 * (x / width).powi(2) - 0.5 * (y / 9.0).powi(2)).exp()) as f32
            });
        }
        let frames = (0..9).collect::<Vec<_>>();
        let mut options = DrizzleOptions {
            out_hw: Some((128, 128)),
            param: 0.55,
            scale: 2.0,
            ..options()
        };
        for angle in [0.0, 11.0] {
            options.epoch_offset_deg = angle;
            options.preserve_transit_detail = false;
            let base = run_drizzle(&dataset, &alignment, &frames, &options).unwrap();
            options.preserve_transit_detail = true;
            let detail = run_drizzle(&dataset, &alignment, &frames, &options).unwrap();
            assert_eq!(detail.transit_detail_frames, 6);
            assert_eq!(detail.weight_map, base.weight_map);
            assert_ne!(detail.image_0to1, base.image_0to1);
        }
    }

    #[test]
    fn transit_chroma_preserves_green_mask_and_coverage() {
        let mut channels: Vec<_> = (0..3).map(|_| Accumulator::new((16, 16))).collect();
        for (c, channel) in channels.iter_mut().enumerate() {
            channel.den.fill(1.0);
            channel.den[(8, 8)] = 0.0;
            for ((_, x), value) in channel.num.indexed_iter_mut() {
                *value = if c == 1 {
                    0.4
                } else {
                    0.4 * if x % 2 == 0 { 0.8 } else { 1.2 }
                };
            }
        }
        let green = channels[1].num.clone();
        let weights: Vec<_> = channels.iter().map(|acc| acc.den.clone()).collect();
        let red = channels[0].num.clone();
        smooth_transit_chroma(&mut channels, 2.0, None).unwrap();
        assert_eq!(channels[1].num, green);
        assert_eq!(channels[0].num[(8, 8)], red[(8, 8)]);
        assert!((channels[0].num[(8, 6)] - 0.4).abs() < (red[(8, 6)] - 0.4).abs());
        assert!(
            channels
                .iter()
                .zip(weights)
                .all(|(acc, den)| acc.den == den)
        );
    }

    #[test]
    fn rejects_invalid_lunar_and_compact_inputs_and_propagates_cancellation() {
        let (dataset, mut alignment) = fixture(1, (24, 28));
        assert!(matches!(
            run_drizzle(&dataset, &alignment, &[], &options()),
            Err(CoreError::InvalidData(_))
        ));
        assert!(matches!(
            run_drizzle(&dataset, &alignment, &[1], &options()),
            Err(CoreError::InvalidData(_))
        ));
        let cancelled = DrizzleOptions {
            cancel_flag: Some(Arc::new(|| true)),
            ..options()
        };
        assert!(matches!(
            run_drizzle(&dataset, &alignment, &[0], &cancelled),
            Err(CoreError::Interrupted)
        ));
        alignment.lunar_ap = Some(LunarAPData {
            ap_centers: Vec::new(),
            ap_size: 24,
            ap_shifts: Array3::zeros((0, 1, 2)),
            ap_quality: Array2::zeros((0, 1)),
            ap_valid: Array2::from_elem((0, 1), false),
            ref_frame_idx: 0,
            has_texture: Vec::new(),
            is_sky: None,
        });
        assert!(matches!(
            run_drizzle(&dataset, &alignment, &[0], &options()),
            Err(CoreError::InvalidData(_))
        ));
    }

    #[test]
    fn lunar_multi_ap_reconstructs_a_stationary_mosaic() -> CoreResult<()> {
        let frames = 5;
        let (height, width) = (128, 160);
        let mut crops = Tensor3::<f32>::zeros(frames, height, width)?;
        let mut terrain = vec![0.0_f32; height * width];
        for y in 0..height {
            for x in 0..width {
                let value =
                    0.43 + 0.11 * (x as f64 / 5.1).cos() + 0.07 * ((x + y) as f64 / 7.3).sin();
                terrain[y * width + x] = value as f32;
                for frame in 0..frames {
                    crops.frame_mut(frame)?[(y, x)] = value as f32;
                }
            }
        }
        let (mut dataset, _) = fixture(frames, (height, width));
        dataset.mode = TargetMode::Lunar;
        dataset.crops = MonoStack::F32(crops);
        dataset.fluxes = vec![0.4; frames];
        dataset.peaks = vec![0.5; frames];
        dataset.sharp_raw = vec![1.0; frames];
        dataset.sharp_norm = vec![1.0; frames];
        dataset.lap_norm = vec![1.0; frames];
        let alignment = crate::align_and_score(&dataset, 0, None, None)?;
        let result = run_drizzle(
            &dataset,
            &alignment,
            &(0..frames).collect::<Vec<_>>(),
            &DrizzleOptions {
                scale: 1.0,
                out_size: 160,
                out_hw: Some((height, width)),
                kernel: DrizzleKernel::Square,
                param: 1.0,
                use_flux_norm: false,
                use_quality_weights: false,
                use_rgb_align: false,
                derot_rate_deg_per_min: 0.0,
                epoch_offset_deg: 0.0,
                keep_frac: None,
                preserve_transit_detail: false,
                smooth_transit_chroma: false,
                progress_cb: None,
                cancel_flag: None,
            },
        )?;
        assert!(result.weight_map.iter().all(|weight| *weight > 0.0));
        let image = result
            .image_0to1
            .view()
            .into_dimensionality::<ndarray::Ix2>()
            .expect("mono output");
        for (index, expected) in terrain.into_iter().enumerate() {
            let actual = image[(index / width, index % width)];
            assert!((actual - expected).abs() <= 1e-6);
        }
        Ok(())
    }

    #[test]
    fn lunar_two_ap_plan_covers_both_search_regions() -> CoreResult<()> {
        let frames = 32;
        let (height, width) = (128, 224);
        let mut crops = Tensor3::<f32>::zeros(frames, height, width)?;
        for frame in 0..frames {
            crops.frame_mut(frame)?.fill(0.4);
        }
        let (mut dataset, mut alignment) = fixture(frames, (height, width));
        dataset.mode = TargetMode::Lunar;
        dataset.is_color = true;
        dataset.crops = MonoStack::F32(crops);
        dataset.bg_vals = vec![vec![0.0; 4]; frames];
        dataset.centroids = vec![[112.0, 64.0]; frames];
        let offsets = [-1.0, -0.5, 0.0, 0.5];
        for frame in 0..16 {
            dataset.centroids[frame][0] += offsets[frame % 4];
            dataset.centroids[frame][1] += offsets[frame / 4];
        }
        alignment.shifts_xy = dataset.centroids.clone();
        alignment.lunar_ap = Some(LunarAPData {
            ap_centers: vec![[48.0, 64.0], [176.0, 64.0]],
            ap_size: 48,
            ap_shifts: Array3::zeros((2, frames, 2)),
            ap_quality: Array2::from_elem((2, frames), 1.0_f64),
            ap_valid: Array2::from_elem((2, frames), true),
            ref_frame_idx: 0,
            has_texture: vec![true, true],
            is_sky: None,
        });
        let plan = crate::build_lunar_sampling_plan(
            &dataset,
            &alignment,
            &(0..frames).collect::<Vec<_>>(),
            true,
            BayerPattern::Rggb,
            2.0,
            &crate::LunarSamplingOptions {
                keep_frac: Some(0.5),
                ..Default::default()
            },
        )?;
        let result = run_lunar_drizzle(
            &dataset,
            &alignment,
            &(0..frames).collect::<Vec<_>>(),
            &plan,
            &DrizzleOptions {
                scale: 2.0,
                out_size: 448,
                out_hw: Some((256, 448)),
                kernel: DrizzleKernel::Gaussian,
                param: 0.35,
                keep_frac: Some(0.5),
                use_flux_norm: false,
                use_rgb_align: true,
                ..DrizzleOptions::default()
            },
        )?;
        assert_eq!(result.keep_pct, 50);
        assert!(
            result
                .weight_map
                .slice(s![104..152, 328..376, ..])
                .iter()
                .all(|weight| *weight > 0.0)
        );
        Ok(())
    }
}
