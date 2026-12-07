//! Kernel width and frame retention recommendations.

use std::sync::Arc;

use ndarray::Axis;
use rustfft::num_complex::Complex64;

use crate::numeric::{fft2_forward, fft2_inverse_normalized, median, percentile};
use crate::{
    AlignmentResult, BayerPattern, CancelFlag, CoreError, CoreResult, ExtractedDataset,
    LunarAPData, LunarAPSelection, LunarSamplingOptions, LunarSamplingPlan, ProgressCallback,
    TargetMode, bayer_channel_slices, build_lunar_sampling_plan,
};

const GAUSSIAN_TRUNCATION: f64 = 2.5;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    #[default]
    Gaussian,
    Square,
}

impl KernelKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Square => "square",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Gaussian => "Gaussian σ",
            Self::Square => "Square pixfrac",
        }
    }

    const fn parameter_label(self) -> &'static str {
        match self {
            Self::Gaussian => "σ",
            Self::Square => "pixfrac",
        }
    }

    const fn default_param(self) -> f64 {
        match self {
            Self::Gaussian => 0.45,
            Self::Square => 0.90,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct KernelRecommendation {
    pub kernel: KernelKind,
    pub param: f64,
    pub est_cv: f64,
    pub min_rel_weight: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KeepRecommendation {
    pub keep_pct: u8,
    pub est_frames: usize,
    pub est_param: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Copy)]
pub struct KernelRecommendationOptions<'a> {
    pub scale: f64,
    pub preferred_kernel: KernelKind,
    pub prefer_sharpness: bool,
    pub prefer_transit_sharpness: bool,
    /// Scores indexed by the original frame number.
    pub quality_scores: Option<&'a [f64]>,
}

impl Default for KernelRecommendationOptions<'_> {
    fn default() -> Self {
        Self {
            scale: 2.0,
            preferred_kernel: KernelKind::Gaussian,
            prefer_sharpness: false,
            prefer_transit_sharpness: false,
            quality_scores: None,
        }
    }
}

fn kernel_candidates(kernel: KernelKind, is_color: bool, scale: f64) -> &'static [f64] {
    match kernel {
        KernelKind::Gaussian => {
            const WIDTHS: [f64; 10] = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.95];
            let start = if scale >= 2.5 && is_color {
                2
            } else {
                usize::from(scale >= 2.5 || (is_color && scale >= 1.8))
            };
            &WIDTHS[start..]
        }
        KernelKind::Square => {
            const WIDTHS: [f64; 11] = [
                0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.15,
            ];
            let start = if scale >= 2.5 {
                4
            } else {
                usize::from(is_color && scale >= 1.8)
            };
            &WIDTHS[start..]
        }
    }
}

/// Median-centered quality weights for the selected frames.
pub fn quality_frame_weights(scores: &[f64]) -> Vec<f64> {
    let center = if scores.iter().any(|score| score.is_nan()) {
        f64::NAN
    } else {
        median(scores)
    };
    scores
        .iter()
        .map(|score| (1.0 + 0.35 * (score - center)).clamp(0.4, 1.8))
        .collect()
}

/// Integer indices from NumPy's linspace, which calculates the step before multiplication.
fn sample_indices(count: usize, target: usize) -> impl Iterator<Item = usize> {
    let step = (count - 1) as f64 / (target - 1) as f64;
    (0..target - 1)
        .map(move |index| (index as f64 * step) as usize)
        .chain(std::iter::once(count - 1))
}

fn centered_phase(value: f64, period: f64) -> f64 {
    (value + 0.5 * period).rem_euclid(period) - 0.5 * period
}

fn square_overlap(delta: f64, half_drop: f64, half_out: f64) -> f64 {
    ((delta + half_out).min(half_drop) - (delta - half_out).max(-half_drop)).max(0.0)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn stddev(values: &[f64], center: f64) -> f64 {
    (values
        .iter()
        .map(|value| (value - center).powi(2))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

#[derive(Clone, Copy)]
struct PhaseMetrics {
    cv: f64,
    minimum: f64,
    effective_frames: f64,
    frame_share: f64,
}

struct CompactPhases {
    x_offsets: Vec<f64>,
    y_offsets: Vec<f64>,
    weights: Vec<f64>,
    period: f64,
    grid: usize,
}

impl CompactPhases {
    fn new(
        shifts: &[[f64; 2]],
        selected: &[usize],
        is_color: bool,
        options: &KernelRecommendationOptions<'_>,
    ) -> CoreResult<Self> {
        let weights = options
            .quality_scores
            .map(|quality| {
                selected
                    .iter()
                    .map(|&index| quality.get(index).copied())
                    .collect::<Option<Vec<_>>>()
                    .map(|scores| quality_frame_weights(&scores))
                    .ok_or_else(|| CoreError::invalid_data("selected frame has no quality score"))
            })
            .transpose()?;
        let sample = if selected.len() > 600 {
            sample_indices(selected.len(), 600).collect()
        } else {
            (0..selected.len()).collect::<Vec<_>>()
        };
        let period = if is_color { 2.0 } else { 1.0 };
        let grid = (period * options.scale * 2.0)
            .round_ties_even()
            .clamp(4.0, 16.0) as usize;
        let step = period / grid as f64;
        let mut frames = Vec::with_capacity(sample.len());
        for &position in &sample {
            let shift = shifts
                .get(selected[position])
                .ok_or_else(|| CoreError::invalid_data("selected frame has no alignment shift"))?;
            frames.push(shift.map(|value| value.rem_euclid(period)));
        }
        let mut x_offsets = Vec::with_capacity(grid * sample.len());
        let mut y_offsets = Vec::with_capacity(grid * sample.len());
        for cell in 0..grid {
            let coordinate = (cell as f64 + 0.5) * step;
            for &[x, y] in &frames {
                x_offsets.push(centered_phase(coordinate - x, period));
                y_offsets.push(centered_phase(coordinate - y, period));
            }
        }
        let weights = sample
            .iter()
            .map(|&index| weights.as_ref().map_or(1.0, |weights| weights[index]))
            .collect();
        Ok(Self {
            x_offsets,
            y_offsets,
            weights,
            period,
            grid,
        })
    }

    fn evaluate(
        &self,
        param: f64,
        kernel: KernelKind,
        scale: f64,
        check_effective: bool,
        check_share: bool,
    ) -> PhaseMetrics {
        let half_out = 0.5 / scale.max(0.5);
        let half_drop = 0.5 * param;
        let limit = match kernel {
            KernelKind::Gaussian => GAUSSIAN_TRUNCATION * param,
            KernelKind::Square => half_drop + half_out,
        };
        let inv_2s2 = 0.5 / (param * param);
        let wrap = ((limit + 0.5 * self.period) / self.period).ceil() as i32;
        let axis_response = |offset: f64| -> f64 {
            (-wrap..=wrap)
                .map(|copy| {
                    let delta = offset + f64::from(copy) * self.period;
                    match kernel {
                        KernelKind::Gaussian if delta.abs() <= limit => {
                            (-delta * delta * inv_2s2).exp()
                        }
                        KernelKind::Gaussian => 0.0,
                        KernelKind::Square => square_overlap(delta, half_drop, half_out),
                    }
                })
                .sum()
        };
        let n = self.weights.len();
        let weighted_x = self
            .x_offsets
            .iter()
            .zip(self.weights.iter().cycle())
            .map(|(&offset, &weight)| axis_response(offset) * weight)
            .collect::<Vec<_>>();
        let response_y = self
            .y_offsets
            .iter()
            .copied()
            .map(axis_response)
            .collect::<Vec<_>>();
        let mut totals = Vec::with_capacity(self.grid * self.grid);
        let mut effective_frames = f64::INFINITY;
        let mut frame_share: f64 = 0.0;
        for y in response_y.chunks_exact(n) {
            for x in weighted_x.chunks_exact(n) {
                let contributions = || y.iter().zip(x).map(|(&a, &b)| a * b);
                let total = contributions().sum::<f64>();
                totals.push(total);
                if check_share {
                    let largest = contributions().fold(0.0_f64, f64::max);
                    frame_share = frame_share.max(largest / total.max(1e-18));
                }
                if check_effective && n >= 12 && total > 0.0 {
                    let squared_sum = contributions().map(|w| w * w).sum::<f64>();
                    effective_frames = effective_frames.min(total * total / squared_sum);
                }
            }
        }
        let center = mean(&totals);
        if center <= 1e-12 {
            return PhaseMetrics {
                cv: 9.99,
                minimum: 0.0,
                effective_frames: 0.0,
                frame_share: 1.0,
            };
        }
        let cv = stddev(&totals, center) / center;
        let minimum = totals.iter().copied().fold(f64::INFINITY, f64::min) / center;
        PhaseMetrics {
            cv,
            minimum,
            effective_frames: if effective_frames.is_finite() && cv <= 0.20 && minimum >= 0.60 {
                effective_frames
            } else {
                0.0
            },
            frame_share,
        }
    }
}

/// Recommend the narrowest supported kernel from the selected subpixel shifts.
pub fn recommend_drizzle_params(
    shifts_xy: &[[f64; 2]],
    selected_indices: &[usize],
    is_color: bool,
    options: &KernelRecommendationOptions<'_>,
) -> CoreResult<KernelRecommendation> {
    let kernel = options.preferred_kernel;
    let n_frames = selected_indices.len();
    if n_frames == 0 {
        return Ok(KernelRecommendation {
            kernel,
            param: kernel.default_param(),
            est_cv: 0.0,
            min_rel_weight: 1.0,
            reason: "无有效帧，使用默认参数".into(),
        });
    }
    let scale = options.scale;
    validate_scale(scale)?;
    let candidates = kernel_candidates(kernel, is_color, scale);
    let sensor = if is_color { "Bayer" } else { "Mono" };
    let phases = CompactPhases::new(shifts_xy, selected_indices, is_color, options)?;
    let check_share = kernel == KernelKind::Gaussian && is_color && !options.prefer_sharpness;
    let share_limit = if check_share {
        0.17_f64.max(1.35 / phases.weights.len() as f64)
    } else {
        1.0
    };
    let (max_cv, min_weight) = match kernel {
        KernelKind::Gaussian if options.prefer_sharpness => (0.30, 0.50),
        KernelKind::Gaussian => (0.13, 0.25),
        KernelKind::Square => (0.21, 0.20),
    };

    let mut low_dither = true;
    let mut single_frame_guarded = false;
    let evaluate = |param| {
        phases.evaluate(
            param,
            kernel,
            scale,
            kernel == KernelKind::Gaussian && options.prefer_transit_sharpness,
            check_share,
        )
    };
    let mut chosen = None;
    let mut transit_coverage = 0.0;
    for &param in candidates {
        let metrics = evaluate(param);
        chosen = Some((param, metrics));
        if metrics.minimum >= min_weight && metrics.cv <= max_cv {
            if metrics.frame_share <= share_limit {
                low_dither = false;
                break;
            }
            single_frame_guarded = true;
        } else if metrics.effective_frames >= 12.0 && metrics.frame_share <= share_limit {
            transit_coverage = metrics.effective_frames;
            low_dither = false;
            break;
        }
    }
    let (param, metrics) =
        chosen.ok_or_else(|| CoreError::invalid_data("missing Drizzle kernel candidates"))?;
    let note = if metrics.minimum <= 1e-12 {
        "相位覆盖不足 · 预计有空洞".into()
    } else if kernel == KernelKind::Square {
        if low_dither && metrics.minimum < 0.05 {
            "亚像素抖动较少，已加大 pixfrac 防空洞".into()
        } else {
            "预计无空洞 · 高锐度重叠".into()
        }
    } else if options.prefer_sharpness && !low_dither {
        format!(
            "月面锐度优先 · 预计最低权重为平均值的 {:.0}%",
            metrics.minimum * 100.0
        )
    } else if transit_coverage > 0.0 {
        format!("凌过锐度优先 · 最低等效覆盖约 {transit_coverage:.1} 帧")
    } else if single_frame_guarded && !low_dither {
        format!(
            "少帧抗网格 · 单帧权重占比最高约 {:.1}%",
            metrics.frame_share * 100.0
        )
    } else if metrics.frame_share > share_limit {
        format!(
            "单帧权重占比最高约 {:.1}%，高于 {:.1}%",
            metrics.frame_share * 100.0,
            share_limit * 100.0
        )
    } else if low_dither && metrics.minimum < 0.05 {
        "亚像素抖动较少，已加大 σ 防空洞".into()
    } else {
        "预计无空洞 · 平滑抗网格".into()
    };
    Ok(KernelRecommendation {
        kernel,
        param,
        est_cv: metrics.cv,
        min_rel_weight: metrics.minimum,
        reason: format!(
            "推荐 {}={param:.2} ({n_frames}帧 {sensor} {scale:.1}× · 预计 CV={:.2} · {note})",
            kernel.label(),
            metrics.cv
        ),
    })
}

fn validate_scale(scale: f64) -> CoreResult<()> {
    if scale.is_finite() && scale > 0.0 {
        Ok(())
    } else {
        Err(CoreError::invalid_data(
            "Drizzle scale must be finite and positive",
        ))
    }
}

fn check_cancelled(cancel: Option<&CancelFlag>) -> CoreResult<()> {
    if cancel.is_some_and(|cancel| cancel()) {
        Err(CoreError::Interrupted)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ApFrame {
    index: usize,
    first: [f64; 2],
    last: [f64; 2],
    center: [f64; 2],
    cos: f64,
    sin: f64,
}

impl ApFrame {
    fn new(plan: &LunarSamplingPlan, ap: &LunarAPSelection, local: usize, index: usize) -> Self {
        let crop_wh = [plan.crop_hw[1], plan.crop_hw[0]];
        let [x, y] = [ap.origins_xy[(local, 0)], ap.origins_xy[(local, 1)]];
        let origin = [f64::from(x), f64::from(y)];
        let first = origin.map(|value| value.max(0.0));
        let last = std::array::from_fn(|axis| {
            (origin[axis] + plan.ap_size as f64).min(crop_wh[axis] as f64) - 1.0
        });
        let center = std::array::from_fn(|axis| ap.centers_xy[(local, axis)] - ap.offset_xy[axis]);
        let (sin, cos) = if plan.has_rotation {
            plan.angles_deg[index].to_radians().sin_cos()
        } else {
            (0.0, 1.0)
        };
        Self {
            index,
            first,
            last,
            center,
            cos,
            sin,
        }
    }

    fn offset(self, plan: &LunarSamplingPlan, channel: usize) -> [f64; 2] {
        std::array::from_fn(|axis| plan.channel_offsets_xy[(channel, self.index, axis)])
    }

    fn projected_bounds(self, plan: &LunarSamplingPlan, channel: usize) -> ([f64; 2], [f64; 2]) {
        let offset = self.offset(plan, channel);
        let scale = plan.channel_scales[channel];
        let [x, y] = std::array::from_fn(|axis| {
            (0.5 * (self.first[axis] + self.last[axis]) - offset[axis]) / scale - self.center[axis]
        });
        let [hx, hy] =
            std::array::from_fn(|axis| 0.5 * (self.last[axis] - self.first[axis]) / scale);
        let (c, s) = (self.cos, self.sin);
        let center = [c * x - s * y, s * x + c * y];
        let extent = [c.abs() * hx + s.abs() * hy, s.abs() * hx + c.abs() * hy];
        (
            std::array::from_fn(|axis| center[axis] - extent[axis]),
            std::array::from_fn(|axis| center[axis] + extent[axis]),
        )
    }
}

struct ContributingAp<'plan> {
    selection: &'plan LunarAPSelection,
    frames: Vec<ApFrame>,
    lower: [f64; 2],
    upper: [f64; 2],
}

impl<'plan> ContributingAp<'plan> {
    fn new(
        plan: &LunarSamplingPlan,
        ap: &'plan LunarAPSelection,
        out_half: [f64; 2],
        padding: f64,
    ) -> Option<Self> {
        let mut contributes = false;
        let mut lower = [f64::INFINITY; 2];
        let mut upper = [f64::NEG_INFINITY; 2];
        let frames = ap
            .indices
            .iter()
            .enumerate()
            .map(|(local, &index)| {
                let frame = ApFrame::new(plan, ap, local, index);
                for channel in 0..plan.channel_scales.len() {
                    let (lo, hi) = frame.projected_bounds(plan, channel);
                    contributes |= (0..2).all(|axis| {
                        lo[axis] <= out_half[axis] + padding
                            && hi[axis] >= -out_half[axis] - padding
                    });
                    for axis in 0..2 {
                        lower[axis] = lower[axis].min(lo[axis]);
                        upper[axis] = upper[axis].max(hi[axis]);
                    }
                }
                frame
            })
            .collect();
        contributes.then_some(Self {
            selection: ap,
            frames,
            lower,
            upper,
        })
    }
}

struct Lattice {
    site: [f64; 2],
    first_site: [f64; 2],
    last_site: [f64; 2],
    offset: [f64; 2],
    magnification: f64,
    projected_limit: f64,
    raw_limit: f64,
}

impl Lattice {
    fn covers(&self, green_xy: [f64; 2], frame: ApFrame, pitch: f64, kernel: KernelKind) -> bool {
        if (0..2).any(|axis| self.first_site[axis] > self.last_site[axis]) {
            return false;
        }
        let raw: [f64; 2] =
            std::array::from_fn(|axis| green_xy[axis] * self.magnification + self.offset[axis]);
        let left: [f64; 2] = std::array::from_fn(|axis| {
            ((raw[axis] - self.site[axis]) / pitch).floor() * pitch + self.site[axis]
        });
        let adjacent = |axis: usize| {
            [left[axis], left[axis] + pitch]
                .map(|site| site.clamp(self.first_site[axis], self.last_site[axis]) - raw[axis])
        };
        let (c, s) = (frame.cos, frame.sin);
        adjacent(0).into_iter().any(|dx| {
            adjacent(1).into_iter().any(|dy| {
                (c * dx - s * dy).abs() <= self.projected_limit
                    && (s * dx + c * dy).abs() <= self.projected_limit
                    && (kernel == KernelKind::Gaussian
                        || (dx.abs() <= self.raw_limit && dy.abs() <= self.raw_limit))
            })
        })
    }
}

/// Validate actual output pixel centers on the transformed raw sample lattices.
fn transformed_ap_has_holes(
    plan: &LunarSamplingPlan,
    ap: &ContributingAp<'_>,
    out_hw: [usize; 2],
    kernel: KernelKind,
    param: f64,
    cancel: Option<&CancelFlag>,
) -> CoreResult<bool> {
    let out_wh = [out_hw[1], out_hw[0]];
    let out_center = out_wh.map(|length| length as f64 / 2.0);
    let low: [usize; 2] = std::array::from_fn(|axis| {
        (ap.lower[axis] * plan.scale + out_center[axis])
            .floor()
            .max(0.0) as usize
    });
    let high: [usize; 2] = std::array::from_fn(|axis| {
        ((ap.upper[axis] * plan.scale + out_center[axis]).ceil() + 1.0).min(out_wh[axis] as f64)
            as usize
    });
    if (0..2).any(|axis| high[axis] <= low[axis]) {
        return Ok(false);
    }
    let slices = bayer_channel_slices(plan.bayer_pattern);
    let bayer = [
        (0, [slices.red.1 as f64, slices.red.0 as f64]),
        (2, [slices.blue.1 as f64, slices.blue.0 as f64]),
    ];
    let mono = [(0, [0.0, 0.0])];
    let sites: &[(usize, [f64; 2])] = if plan.is_color { &bayer } else { &mono };
    let pitch = if plan.is_color { 2.0 } else { 1.0 };
    let support = GAUSSIAN_TRUNCATION * param - 1e-10;
    let width = high[0] - low[0];
    let rows = (65536 / width).max(1);
    // Bits 0 and 1 track unresolved phase channels. Bit 2 marks observed interior.
    const INTERIOR: u8 = 4;
    let channel_mask = (1_u8 << sites.len()) - 1;
    for start in (low[1]..high[1]).step_by(rows) {
        let end = (start + rows).min(high[1]);
        let mut pixels = vec![channel_mask; (end - start) * width];
        let mut remaining = pixels.len();
        for frame in &ap.frames {
            check_cancelled(cancel)?;
            if remaining == 0 {
                break;
            }
            let mut interior_first = [f64::NEG_INFINITY; 2];
            let mut interior_last = [f64::INFINITY; 2];
            let (c, s) = (frame.cos, frame.sin);
            let axis_extent = c.abs() + s.abs();
            let lattices = sites
                .iter()
                .map(|&(channel, site)| {
                    let offset = frame.offset(plan, channel);
                    let magnification = plan.channel_scales[channel];
                    for axis in 0..2 {
                        interior_first[axis] = interior_first[axis]
                            .max((frame.first[axis] + pitch / 2.0 - offset[axis]) / magnification);
                        interior_last[axis] = interior_last[axis]
                            .min((frame.last[axis] - pitch / 2.0 - offset[axis]) / magnification);
                    }
                    let half_out = 0.5 * magnification / plan.scale;
                    Lattice {
                        site,
                        offset,
                        magnification,
                        first_site: std::array::from_fn(|axis| {
                            frame.first[axis] + (site[axis] - frame.first[axis]).rem_euclid(pitch)
                        }),
                        last_site: std::array::from_fn(|axis| {
                            frame.last[axis] - (frame.last[axis] - site[axis]).rem_euclid(pitch)
                        }),
                        projected_limit: match kernel {
                            KernelKind::Square => param / 2.0 * axis_extent + half_out - 1e-4,
                            KernelKind::Gaussian => support,
                        },
                        raw_limit: param / 2.0 + half_out * axis_extent - 1e-4,
                    }
                })
                .collect::<Vec<_>>();
            for (row, line) in pixels.chunks_exact_mut(width).enumerate() {
                let y = ((start + row) as f64 - out_center[1]) / plan.scale;
                for (col, pixel) in line.iter_mut().enumerate() {
                    if *pixel & channel_mask == 0 {
                        continue;
                    }
                    let x = ((low[0] + col) as f64 - out_center[0]) / plan.scale;
                    let green = [
                        c * x + s * y + frame.center[0],
                        -s * x + c * y + frame.center[1],
                    ];
                    let inside = (0..2).all(|axis| {
                        green[axis] >= interior_first[axis] && green[axis] <= interior_last[axis]
                    });
                    if inside {
                        *pixel |= INTERIOR;
                        if kernel == KernelKind::Gaussian && support >= pitch / 2.0 * axis_extent {
                            *pixel &= !channel_mask;
                        }
                    }
                    for (channel, lattice) in lattices.iter().enumerate() {
                        let bit = 1 << channel;
                        if *pixel & bit != 0 && lattice.covers(green, *frame, pitch, kernel) {
                            *pixel &= !bit;
                        }
                    }
                    if *pixel & channel_mask == 0 {
                        remaining -= 1;
                    }
                }
            }
        }
        if pixels
            .iter()
            .any(|&pixel| pixel & INTERIOR != 0 && pixel & channel_mask != 0)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

const LUNAR_GRID: usize = 32;

struct LunarPhases {
    spectra: Vec<Vec<Vec<Complex64>>>,
    half_out: Vec<f64>,
    period: f64,
}

#[derive(Clone, Copy)]
struct LunarMetrics {
    holes: usize,
    weak: f64,
    cv90: f64,
    minimum: f64,
}

impl LunarPhases {
    fn new(
        plan: &LunarSamplingPlan,
        aps: &[ContributingAp<'_>],
        cancel: Option<&CancelFlag>,
    ) -> CoreResult<Self> {
        let grid = LUNAR_GRID;
        let period = if plan.is_color { 2.0 } else { 1.0 };
        let half_out = plan
            .channel_scales
            .iter()
            .step_by(2)
            .map(|factor| 0.5 * factor / plan.scale)
            .collect::<Vec<_>>();
        let mut spectra = Vec::with_capacity(aps.len());
        for ap in aps {
            check_cancelled(cancel)?;
            let ap = ap.selection;
            let axes = ap
                .phases_xy
                .axis_iter(Axis(0))
                .map(|phases| {
                    let mut histogram = [0.0_f32; LUNAR_GRID * LUNAR_GRID];
                    for (xy, weight) in phases.outer_iter().zip(&ap.weights) {
                        let cell = |value: f64| {
                            ((value * (grid as f64 / period) + 0.5).floor() as i32)
                                .rem_euclid(grid as i32) as usize
                        };
                        let index = cell(xy[1]) * grid + cell(xy[0]);
                        histogram[index] = (f64::from(histogram[index]) + weight) as f32;
                    }
                    let mut spectrum = histogram
                        .iter()
                        .map(|&weight| Complex64::new(f64::from(weight), 0.0))
                        .collect::<Vec<_>>();
                    fft2_forward(&mut spectrum, grid, grid);
                    spectrum
                })
                .collect();
            spectra.push(axes);
        }
        Ok(Self {
            spectra,
            half_out,
            period,
        })
    }

    fn evaluate(
        &self,
        kernel: KernelKind,
        param: f64,
        cancel: Option<&CancelFlag>,
    ) -> CoreResult<LunarMetrics> {
        check_cancelled(cancel)?;
        let grid = LUNAR_GRID;
        let limit = match kernel {
            KernelKind::Gaussian => GAUSSIAN_TRUNCATION * param,
            KernelKind::Square => 0.5 * param + self.half_out.iter().copied().fold(0.0, f64::max),
        };
        let wraps = ((limit + self.period / 2.0) / self.period).ceil() as i32;
        let responses = self
            .half_out
            .iter()
            .map(|&half_out| {
                let axis = std::array::from_fn::<_, LUNAR_GRID, _>(|cell| {
                    let center =
                        centered_phase(cell as f64 / grid as f64 * self.period, self.period);
                    let mut axis_sum = 0.0_f32;
                    for offset in -wraps..=wraps {
                        let delta = center + f64::from(offset) * self.period;
                        let weight = match kernel {
                            KernelKind::Gaussian if delta.abs() <= limit => {
                                (-0.5 * (delta / param).powi(2)).exp()
                            }
                            KernelKind::Gaussian => 0.0,
                            KernelKind::Square => square_overlap(delta, param / 2.0, half_out),
                        };
                        axis_sum = (f64::from(axis_sum) + weight) as f32;
                    }
                    f64::from(axis_sum)
                });
                let mut response = (0..grid)
                    .flat_map(|y| (0..grid).map(move |x| Complex64::new(axis[y] * axis[x], 0.0)))
                    .collect::<Vec<_>>();
                fft2_forward(&mut response, grid, grid);
                response
            })
            .collect::<Vec<_>>();

        let (mut minima, mut cvs) = (
            Vec::with_capacity(self.spectra.len()),
            Vec::with_capacity(self.spectra.len()),
        );
        let mut weights = [0.0; LUNAR_GRID * LUNAR_GRID];
        let mut convolution = [Complex64::default(); LUNAR_GRID * LUNAR_GRID];
        for spectra in self.spectra.chunks(64) {
            check_cancelled(cancel)?;
            for ap in spectra {
                let (mut minimum, mut cv) = (f64::INFINITY, 0.0_f64);
                for (spectrum, response) in ap.iter().zip(&responses) {
                    for ((&sample, &kernel), product) in
                        spectrum.iter().zip(response).zip(&mut convolution)
                    {
                        *product = sample * kernel;
                    }
                    fft2_inverse_normalized(&mut convolution, grid, grid);
                    for (weight, value) in weights.iter_mut().zip(&convolution) {
                        *weight = value.re;
                    }
                    let center = mean(&weights);
                    let denominator = center.max(1e-12);
                    let min_weight = weights.iter().copied().fold(f64::INFINITY, f64::min);
                    minimum = minimum.min((min_weight / denominator).max(0.0));
                    cv = cv.max(stddev(&weights, center) / denominator);
                }
                minima.push(minimum);
                cvs.push(cv);
            }
        }
        Ok(LunarMetrics {
            holes: minima.iter().filter(|&&minimum| minimum < 1e-6).count(),
            weak: percentile(&minima, 0.10),
            cv90: percentile(&cvs, 0.90),
            minimum: minima.into_iter().fold(f64::INFINITY, f64::min),
        })
    }
}

/// Recommend a lunar kernel from the APs that intersect the requested output canvas.
pub fn recommend_lunar_drizzle_params(
    plan: &LunarSamplingPlan,
    kernel: KernelKind,
    out_hw: Option<[usize; 2]>,
    verify_coverage: bool,
    cancel: Option<&CancelFlag>,
) -> CoreResult<KernelRecommendation> {
    validate_scale(plan.scale)?;
    let out_hw = out_hw.unwrap_or_else(|| {
        plan.crop_hw
            .map(|length| ((length as f64 * plan.scale).round_ties_even() as usize / 2 * 2).max(64))
    });
    let mut candidates = kernel_candidates(kernel, plan.is_color, plan.scale).to_vec();
    if kernel == KernelKind::Square && plan.requires_coverage_check() {
        candidates.extend([1.30, 1.50]);
    }
    let out_half = [out_hw[1], out_hw[0]].map(|length| length as f64 / (2.0 * plan.scale));
    let max_candidate = candidates.len() - 1;
    let max_param = candidates[max_candidate];
    let max_drop = max_param
        / plan
            .channel_scales
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
    let padding = match kernel {
        KernelKind::Gaussian => GAUSSIAN_TRUNCATION * max_drop,
        KernelKind::Square => std::f64::consts::SQRT_2 * max_drop / 2.0 + 0.5 / plan.scale,
    };
    let mut aps = Vec::new();
    for ap in &plan.aps {
        check_cancelled(cancel)?;
        if let Some(ap) = ContributingAp::new(plan, ap, out_half, padding) {
            aps.push(ap);
        }
    }
    if aps.is_empty() {
        return Ok(KernelRecommendation {
            kernel,
            param: kernel.default_param(),
            est_cv: 0.0,
            min_rel_weight: 0.0,
            reason: "没有可用的 AP 帧".into(),
        });
    }
    if aps.iter().any(|ap| !ap.selection.is_sky) {
        aps.retain(|ap| !ap.selection.is_sky);
    }
    let phases = LunarPhases::new(plan, &aps, cancel)?;
    let (max_cv, min_weight) = match kernel {
        KernelKind::Gaussian if plan.has_rotation => (0.13, 0.25),
        KernelKind::Gaussian => (0.30, 0.50),
        KernelKind::Square => (0.21, 0.20),
    };
    let mut best = 0;
    let mut metrics = phases.evaluate(kernel, candidates[0], cancel)?;
    for (index, &param) in candidates.iter().enumerate() {
        let candidate = if index == 0 {
            metrics
        } else {
            phases.evaluate(kernel, param, cancel)?
        };
        let meets_threshold =
            candidate.holes == 0 && candidate.weak >= min_weight && candidate.cv90 <= max_cv;
        if meets_threshold
            || (candidate.holes, candidate.cv90, -candidate.weak)
                < (metrics.holes, metrics.cv90, -metrics.weak)
        {
            best = index;
            metrics = candidate;
        }
        if meets_threshold {
            break;
        }
    }
    let mut coverage = if metrics.holes == 0 {
        "内部预计无空洞".into()
    } else {
        format!("{} 块可能有空洞", metrics.holes)
    };
    if verify_coverage && plan.requires_coverage_check() {
        let has_holes = |index: usize| -> CoreResult<bool> {
            for ap in &aps {
                if transformed_ap_has_holes(plan, ap, out_hw, kernel, candidates[index], cancel)? {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        let mut actual_holes = has_holes(best)?;
        if actual_holes && best < max_candidate {
            let (mut lo, mut hi) = (best, max_candidate);
            actual_holes = has_holes(hi)?;
            if !actual_holes {
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if has_holes(mid)? {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            best = hi;
            metrics = phases.evaluate(kernel, candidates[best], cancel)?;
        }
        let transform = if plan.has_rotation {
            "消旋后"
        } else {
            "色差校正后"
        };
        let outcome = if actual_holes {
            metrics.minimum = 0.0;
            if kernel == KernelKind::Square {
                "检出空洞，可尝试 Gaussian"
            } else {
                "检出空洞"
            }
        } else {
            "覆盖通过"
        };
        coverage = format!("{transform} AP 内区{outcome}");
    }
    let param = candidates[best];
    let channels = if plan.is_color { "R/B" } else { "Mono" };
    Ok(KernelRecommendation {
        kernel,
        param,
        est_cv: metrics.cv90,
        min_rel_weight: metrics.minimum,
        reason: format!(
            "推荐 {}={param:.2} · {} 个 AP 的 {channels} 相位估算 · {coverage} · 相位 CV P90={:.2}",
            kernel.label(),
            aps.len(),
            metrics.cv90
        ),
    })
}

#[derive(Clone)]
pub struct KeepRecommendationOptions<'a> {
    pub scale: f64,
    pub preferred_kernel: KernelKind,
    pub use_quality_weights: bool,
    pub use_rgb_align: bool,
    pub derot_rate_deg_per_min: f64,
    pub epoch_offset_deg: f64,
    /// Optional (height, width) for lunar coverage estimates.
    pub out_hw: Option<[usize; 2]>,
    pub progress: Option<&'a ProgressCallback>,
    pub cancel_flag: Option<Arc<CancelFlag>>,
}

impl Default for KeepRecommendationOptions<'_> {
    fn default() -> Self {
        Self {
            scale: 2.0,
            preferred_kernel: KernelKind::Gaussian,
            use_quality_weights: false,
            use_rgb_align: true,
            derot_rate_deg_per_min: 0.0,
            epoch_offset_deg: 0.0,
            out_hw: None,
            progress: None,
            cancel_flag: None,
        }
    }
}

#[derive(Clone, Copy)]
struct KeepCandidate {
    pct: u8,
    count: usize,
    param: f64,
    cv: f64,
    cutoff: f64,
}

fn rounded_count(available: usize, pct: u8) -> usize {
    (available as f64 * f64::from(pct) / 100.0)
        .round_ties_even()
        .max(1.0) as usize
}

fn clean_cutoff(quality: &[f64]) -> (usize, u8) {
    let clean = quality.iter().filter(|&&score| score >= -1.25).count();
    let count = clean.max(quality.len().div_ceil(2));
    let pct = (100.0 * count as f64 / quality.len() as f64).round_ties_even() as u8;
    (count, pct.clamp(5, 100))
}

fn balanced_candidate(
    candidates: &[KeepCandidate],
    quality: &[f64],
    target: usize,
    preferred_min: usize,
) -> KeepCandidate {
    let hi = percentile(quality, 0.95);
    let lo = percentile(quality, 0.05);
    let span = (hi - lo).max(1e-9);
    let normalized = quality
        .iter()
        .map(|q| ((q - lo) / span).clamp(0.0, 1.1))
        .collect::<Vec<_>>();
    let mut eligible = candidates
        .iter()
        .copied()
        .filter(|c| c.cutoff >= -0.35)
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        eligible.extend_from_slice(candidates);
    }
    if eligible.iter().any(|c| c.count >= preferred_min) {
        eligible.retain(|c| c.count >= preferred_min);
    }
    let best_param = eligible
        .iter()
        .map(|c| c.param)
        .fold(f64::INFINITY, f64::min);
    let score = |c: KeepCandidate| {
        let q = &normalized[..c.count.min(normalized.len())];
        let cut = q[q.len() - 1];
        let snr = (c.count.min(target) as f64 / target as f64).sqrt();
        let cv = 1.0 / (1.0 + 0.55 * (c.cv - 0.12).max(0.0));
        let sharp = 0.25 + 0.75 * mean(q);
        let knee = if cut >= 0.45 {
            1.0
        } else {
            (0.45 + 0.55 / 0.45 * cut).max(0.45)
        };
        let kernel = 1.0 / (1.0 + 2.5 * (c.param - best_param).max(0.0));
        snr * cv * sharp * knee * kernel
    };
    let mut best = eligible[0];
    let mut best_score = score(best);
    for c in eligible.into_iter().skip(1) {
        let candidate_score = score(c);
        if candidate_score > best_score || (candidate_score == best_score && c.pct < best.pct) {
            best = c;
            best_score = candidate_score;
        }
    }
    best
}

fn candidate_progress(
    step: usize,
    steps: usize,
    options: &KeepRecommendationOptions<'_>,
) -> CoreResult<()> {
    check_cancelled(options.cancel_flag.as_deref())?;
    if let Some(progress) = options.progress {
        progress(
            (100 * step / steps) as u8,
            &format!("正在评估保留比例（{}/{steps}）…", step + 1),
        );
    }
    Ok(())
}

fn default_keep(kernel: KernelKind, reason: &str) -> KeepRecommendation {
    KeepRecommendation {
        keep_pct: 50,
        est_frames: 0,
        est_param: kernel.default_param(),
        reason: reason.into(),
    }
}

fn compact_keep(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    mut order: Vec<usize>,
    is_color: bool,
    options: &KeepRecommendationOptions<'_>,
) -> CoreResult<KeepRecommendation> {
    let scores = &alignment.quality_score;
    if order.iter().any(|&index| index >= scores.len()) {
        return Err(CoreError::invalid_data(
            "included frame has no quality score",
        ));
    }
    // Use descending frame index as the deterministic tiebreaker for equal scores.
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| b.cmp(&a)));
    let quality = order.iter().map(|&index| scores[index]).collect::<Vec<_>>();
    let available = order.len();
    let (clean_count, clean_pct) = clean_cutoff(&quality);
    let mut pcts = if available <= 40 {
        let start = clean_count
            .min(8)
            .max((0.50 * available as f64).round_ties_even() as usize);
        (start..=clean_count)
            .map(|count| {
                (100.0 * count as f64 / available as f64)
                    .round_ties_even()
                    .clamp(5.0, 100.0) as u8
            })
            .collect::<Vec<_>>()
    } else {
        let min_keep = clean_count.min(if is_color { 24 } else { 12 });
        [10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90]
            .into_iter()
            .chain(std::iter::once(clean_pct))
            .filter(|&pct| pct <= clean_pct && rounded_count(available, pct) >= min_keep)
            .collect::<Vec<_>>()
    };
    pcts.sort_unstable();
    pcts.dedup();
    if pcts.is_empty() {
        pcts.push(clean_pct);
    }
    let transit = dataset.mode == TargetMode::Transit;
    let compact_options = KernelRecommendationOptions {
        prefer_sharpness: false,
        prefer_transit_sharpness: transit
            && !options.use_quality_weights
            && options.derot_rate_deg_per_min == 0.0
            && options.epoch_offset_deg == 0.0,
        quality_scores: options.use_quality_weights.then_some(scores),
        preferred_kernel: options.preferred_kernel,
        scale: options.scale,
    };
    let mut candidates = Vec::with_capacity(pcts.len());
    for (step, &pct) in pcts.iter().enumerate() {
        candidate_progress(step, pcts.len(), options)?;
        let count = rounded_count(available, pct).min(available);
        let rec = recommend_drizzle_params(
            &alignment.shifts_xy,
            &order[..count],
            is_color,
            &compact_options,
        )?;
        candidates.push(KeepCandidate {
            pct,
            count,
            param: rec.param,
            cv: rec.est_cv,
            cutoff: quality[count - 1],
        });
    }
    let is_small = available <= 40 || transit;
    let chosen = if is_small {
        let best = candidates
            .iter()
            .map(|c| c.param)
            .fold(f64::INFINITY, f64::min);
        let pool = || candidates.iter().rev().filter(|c| c.param <= best + 1e-6);
        *pool()
            .find(|c| c.cutoff >= -1.0)
            .or_else(|| pool().next())
            .unwrap_or(&candidates[0])
    } else {
        let (target, min_count) = match (is_color, dataset.raw_max <= 255.5) {
            (true, true) => (150, 48),
            (true, false) => (90, 40),
            (false, _) => (60, 20),
        };
        balanced_candidate(&candidates, &quality, target, clean_count.min(min_count))
    };
    let p_lbl = options.preferred_kernel.parameter_label();
    let KeepCandidate {
        pct, count, param, ..
    } = chosen;
    let explanation = if is_small {
        "剔除明显模糊帧并保持核"
    } else {
        "兼顾锐度、信噪比与最紧核"
    };
    Ok(KeepRecommendation {
        keep_pct: pct,
        est_frames: count,
        est_param: param,
        reason: format!(
            "推荐保留 {pct}% ({count}/{available} 帧 · {explanation} {p_lbl}={param:.2})"
        ),
    })
}

fn subset_lunar(lunar: &LunarAPData) -> LunarAPData {
    let has_texture = lunar.has_texture.iter().any(|&textured| textured);
    let mut aps = (0..lunar.ap_centers.len())
        .filter(|&index| !has_texture || lunar.has_texture[index])
        .collect::<Vec<_>>();
    if let Some(sky) = &lunar.is_sky
        && aps.iter().any(|&index| !sky[index])
    {
        aps.retain(|&index| !sky[index]);
    }
    if aps.len() > 120 {
        aps = sample_indices(aps.len(), 120)
            .map(|index| aps[index])
            .collect();
    }
    LunarAPData {
        ap_centers: aps.iter().map(|&index| lunar.ap_centers[index]).collect(),
        ap_size: lunar.ap_size,
        ap_shifts: lunar.ap_shifts.select(Axis(0), &aps),
        ap_quality: lunar.ap_quality.select(Axis(0), &aps),
        ap_valid: lunar.ap_valid.select(Axis(0), &aps),
        ref_frame_idx: lunar.ref_frame_idx,
        has_texture: aps.iter().map(|&index| lunar.has_texture[index]).collect(),
        is_sky: lunar
            .is_sky
            .as_ref()
            .map(|sky| aps.iter().map(|&index| sky[index]).collect()),
    }
}

fn local_count(plan: &LunarSamplingPlan) -> usize {
    let counts = plan
        .aps
        .iter()
        .filter(|ap| !ap.indices.is_empty())
        .map(|ap| ap.indices.len() as f64)
        .collect::<Vec<_>>();
    if counts.is_empty() {
        0
    } else {
        median(&counts).round_ties_even() as usize
    }
}

fn local_quality_curve(lunar: &LunarAPData, plan: &LunarSamplingPlan, count: usize) -> Vec<f64> {
    let curves = plan
        .aps
        .iter()
        .enumerate()
        .filter_map(|(ap_index, ap)| {
            let mut scores = ap
                .indices
                .iter()
                .map(|&frame| lunar.ap_quality[(ap_index, frame)])
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>();
            if scores.is_empty() {
                return None;
            }
            let center = median(&scores);
            let deviations = scores
                .iter()
                .map(|score| (score - center).abs())
                .collect::<Vec<_>>();
            let denominator = (1.4826 * median(&deviations))
                .max(stddev(&scores, mean(&scores)))
                .max(1e-9);
            scores.sort_unstable_by(|a, b| b.total_cmp(a));
            Some(
                scores
                    .into_iter()
                    .map(|q| (q - center) / denominator)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let mut values = Vec::with_capacity(curves.len());
    (0..count)
        .map(|index| {
            values.clear();
            values.extend(curves.iter().map(|curve| {
                let position =
                    index as f64 / count.saturating_sub(1).max(1) as f64 * (curve.len() - 1) as f64;
                let left = position.floor() as usize;
                let right = position.ceil() as usize;
                curve[left] + (curve[right] - curve[left]) * (position - left as f64)
            }));
            if values.is_empty() {
                0.0
            } else {
                median(&values)
            }
        })
        .collect()
}

fn lunar_keep(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    valid: &[usize],
    is_color: bool,
    bayer_pattern: BayerPattern,
    options: &KeepRecommendationOptions<'_>,
) -> CoreResult<KeepRecommendation> {
    let Some(lunar) = &alignment.lunar_ap else {
        return Err(CoreError::invalid_data("需要月面 AP 配准结果"));
    };
    // The sampling plan reads shifts, chromatic calibration and AP data from alignment.
    // Its reference image and the unused compact statistics need not be copied.
    let sub_align = AlignmentResult {
        shifts_xy: alignment.shifts_xy.clone(),
        rgb_offsets_2x: alignment.rgb_offsets_2x,
        rgb_scales: alignment.rgb_scales,
        lunar_ap: Some(subset_lunar(lunar)),
        alphas: Vec::new(),
        q_sharp: Vec::new(),
        nrmse: Vec::new(),
        quality_score: Vec::new(),
        reference_model: ndarray::Array3::zeros((0, 0, 0)),
    };
    let plan_for = |keep_frac| {
        let plan_options = LunarSamplingOptions {
            keep_frac,
            use_quality_weights: options.use_quality_weights,
            use_rgb_align: options.use_rgb_align,
            derot_rate_deg_per_min: options.derot_rate_deg_per_min,
            epoch_offset_deg: options.epoch_offset_deg,
            cancel_flag: options.cancel_flag.clone(),
        };
        build_lunar_sampling_plan(
            dataset,
            &sub_align,
            valid,
            is_color,
            bayer_pattern,
            options.scale,
            &plan_options,
        )
    };
    let kernel = options.preferred_kernel;
    let full = plan_for(None)?;
    let n_local = local_count(&full);
    if n_local == 0 {
        return Ok(default_keep(kernel, "所评估的 AP 没有可用帧，使用默认 50%"));
    }
    let quality = local_quality_curve(sub_align.lunar_ap.as_ref().unwrap_or(lunar), &full, n_local);
    let (clean_count, clean_pct) = clean_cutoff(&quality);
    let min_keep = clean_count.min(if is_color { 20 } else { 10 });
    let mut pcts = [15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90]
        .into_iter()
        .filter(|&pct| pct < clean_pct)
        .chain(std::iter::once(clean_pct))
        .filter(|&pct| rounded_count(n_local, pct) >= min_keep)
        .collect::<Vec<_>>();
    if pcts.is_empty() {
        pcts.push(clean_pct);
    }
    let mut candidates = Vec::with_capacity(pcts.len());
    for (step, &pct) in pcts.iter().enumerate() {
        candidate_progress(step, pcts.len(), options)?;
        let partial;
        let plan = if pct == 100 {
            &full
        } else {
            partial = plan_for(Some(f64::from(pct) / 100.0))?;
            &partial
        };
        let count = local_count(plan);
        let rec = recommend_lunar_drizzle_params(
            plan,
            kernel,
            options.out_hw,
            false,
            options.cancel_flag.as_deref(),
        )?;
        candidates.push(KeepCandidate {
            pct,
            count,
            param: rec.param,
            cv: rec.est_cv,
            cutoff: quality[(count - 1).min(quality.len() - 1)],
        });
    }
    let (target, min_count) = match (is_color, dataset.raw_max <= 255.5) {
        (true, true) => (75, 36),
        (true, false) => (55, 28),
        (false, true) => (50, 16),
        (false, false) => (35, 16),
    };
    let KeepCandidate {
        pct, count, param, ..
    } = balanced_candidate(&candidates, &quality, target, clean_count.min(min_count));
    let p_lbl = kernel.parameter_label();
    Ok(KeepRecommendation {
        keep_pct: pct,
        est_frames: count,
        est_param: param,
        reason: format!(
            "推荐保留 {pct}% (所评估 AP 入选帧数中位数 {count} · 兼顾锐度、信噪比与局部核 {p_lbl}={param:.2})"
        ),
    })
}

/// Recommend a frame budget using the quality curve and predicted kernel width.
pub fn recommend_keep_pct(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    is_color: bool,
    bayer_pattern: BayerPattern,
    options: &KeepRecommendationOptions<'_>,
) -> CoreResult<KeepRecommendation> {
    let valid = dataset
        .included
        .iter()
        .enumerate()
        .filter_map(|(index, &included)| included.then_some(index))
        .collect::<Vec<_>>();
    if valid.is_empty() {
        return Ok(default_keep(
            options.preferred_kernel,
            "无有效帧，使用默认 50%",
        ));
    }
    validate_scale(options.scale)?;
    if alignment.lunar_ap.is_some() {
        lunar_keep(dataset, alignment, &valid, is_color, bayer_pattern, options)
    } else {
        compact_keep(dataset, alignment, valid, is_color, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MonoStack, Tensor3};
    use ndarray::{Array2, Array3};

    fn assert_metrics(
        rec: &KernelRecommendation,
        param: f64,
        cv: f64,
        minimum: f64,
        tolerance: f64,
    ) {
        assert_eq!(rec.param, param, "{rec:?}");
        assert!((rec.est_cv - cv).abs() < tolerance, "CV: {rec:?} vs {cv}");
        assert!(
            (rec.min_rel_weight - minimum).abs() < tolerance,
            "minimum: {rec:?} vs {minimum}"
        );
    }

    fn phase_grid(phases: [f64; 4]) -> Vec<[f64; 2]> {
        phases
            .into_iter()
            .flat_map(|x| phases.map(|y| [x, y]))
            .collect()
    }

    #[test]
    fn compact_gaussian_and_square_match_python() -> CoreResult<()> {
        let shifts = phase_grid([-0.42, -0.14, 0.14, 0.42]);
        let selected = (0..shifts.len()).collect::<Vec<_>>();
        let mut options = KernelRecommendationOptions::default();
        let regular = recommend_drizzle_params(&shifts, &selected, true, &options)?;
        assert_metrics(
            &regular,
            0.70,
            0.09700430191971317,
            0.8386203123516517,
            1e-12,
        );
        options.prefer_sharpness = true;
        let sharp = recommend_drizzle_params(&shifts, &selected, true, &options)?;
        assert_metrics(&sharp, 0.55, 0.2590420289399208, 0.5807036351376113, 1e-12);
        assert!(sharp.reason.contains("最低权重为平均值的 58%"));

        options.preferred_kernel = KernelKind::Square;
        let square = recommend_drizzle_params(&shifts, &selected, true, &options)?;
        assert_metrics(
            &square,
            1.15,
            0.5781189411114213,
            0.25436672967863877,
            1e-12,
        );
        options.scale = 3.0;
        let mono_shifts = shifts
            .iter()
            .map(|xy| xy.map(|value| value * 0.5))
            .collect::<Vec<_>>();
        let square = recommend_drizzle_params(&mono_shifts, &selected, false, &options)?;
        assert_metrics(
            &square,
            0.85,
            0.16302933455707208,
            0.7477162629757785,
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn compact_transit_requires_effective_frames_and_limits_dominant_bayer_frame() -> CoreResult<()>
    {
        // NumPy default_rng(5).uniform(0, 2, (26, 2)).
        let shifts = [
            [1.6100058474907604, 1.6158815794729875],
            [1.030651122084284, 0.5716027601762832],
            [0.10786140476331285, 0.7667377615710365],
            [0.8169464108399973, 0.09055038780489033],
            [0.09751542145433612, 1.9983522301301428],
            [1.3047382231759754, 0.4690204033396479],
            [0.8698951044502841, 1.9483723865185107],
            [1.7953552162170976, 1.688462075217482],
            [0.7848093286695563, 0.9860460374634852],
            [1.353378703662132, 0.12160542591611212],
            [1.1111922338414468, 0.5429032090602031],
            [1.7593023466698443, 0.12842887462438202],
            [1.35836306604273, 1.7401770046550067],
            [0.4546370503218162, 1.790896478828252],
            [1.74439093604867, 0.0370344353404215],
            [1.4149911346743547, 0.0023993671736572963],
            [1.006727931107329, 0.8733341043513054],
            [0.4065056722291296, 0.6498852891512121],
            [1.6124306620540871, 0.6329041748089803],
            [0.2980771670671116, 1.3970239806366216],
            [0.8970882015207524, 1.597878981926268],
            [0.47103291461234287, 0.6395693086365726],
            [1.5997590521099068, 1.0141362778467826],
            [1.012770002843142, 0.472388256791727],
            [0.02907256072762654, 1.8664478004508673],
            [0.17165158217365994, 1.68985360294722],
        ];
        let selected = (0..shifts.len()).collect::<Vec<_>>();
        let mut options = KernelRecommendationOptions::default();
        assert_eq!(
            recommend_drizzle_params(&shifts, &selected, true, &options)?.param,
            0.50
        );
        options.prefer_transit_sharpness = true;
        let transit = recommend_drizzle_params(&shifts, &selected, true, &options)?;
        assert_metrics(
            &transit,
            0.45,
            0.14652652011751424,
            0.7881760501307955,
            1e-12,
        );
        assert!(transit.reason.contains("最低等效覆盖约 13.3 帧"));
        assert_eq!(
            recommend_drizzle_params(&shifts, &selected[..15], true, &options)?.param,
            0.60
        );

        let shifts = phase_grid([0.25, 0.75, 1.25, 1.75]);
        let guarded = recommend_drizzle_params(&shifts, &selected[..15], true, &options)?;
        assert_metrics(
            &guarded,
            0.55,
            0.030490858653007144,
            0.9318296786885036,
            1e-12,
        );
        assert!(guarded.reason.contains("单帧权重占比"));
        let mono = shifts
            .iter()
            .map(|xy| xy.map(|value| value * 0.5))
            .collect::<Vec<_>>();
        assert_eq!(
            recommend_drizzle_params(&mono, &selected[..15], false, &options)?.param,
            0.30
        );
        Ok(())
    }

    #[test]
    fn weighted_compact_recommendation_and_sampling_match_python() -> CoreResult<()> {
        // NumPy 32 + default_rng(1).uniform(-1, 1, (15, 2)).
        let shifts = [
            [32.023643249400514, 32.90092739265187],
            [31.288319225439267, 32.897298894274485],
            [31.62366290402097, 31.84665289794515],
            [32.65540518764088, 31.81839827273832],
            [32.09918737534612, 31.055118226486137],
            [32.50702621734961, 32.07628662643856],
            [31.659463432998184, 32.57685740685681],
            [31.60638965858329, 31.906995778961303],
            [31.26808339449433, 31.806225972894257],
            [31.4069104813523, 31.5246266808837],
            [32.500729345260105, 31.56081751597208],
            [31.97038194886327, 32.96147439960248],
            [32.92331438732757, 32.449579881547066],
            [32.08245371109487, 31.55378240809074],
            [31.321304017550254, 32.93985082643226],
        ];
        let selected = (0..shifts.len()).collect::<Vec<_>>();
        let mut scores = [0.0; 15];
        scores[0] = 3.0;
        let equal = recommend_drizzle_params(
            &shifts,
            &selected,
            true,
            &KernelRecommendationOptions::default(),
        )?;
        assert_metrics(&equal, 0.55, 0.07636275175034515, 0.854043213866209, 1e-12);
        let weighted = recommend_drizzle_params(
            &shifts,
            &selected,
            true,
            &KernelRecommendationOptions {
                quality_scores: Some(&scores),
                ..Default::default()
            },
        )?;
        assert_metrics(
            &weighted,
            0.70,
            0.02643518420024241,
            0.9544587037221415,
            1e-12,
        );
        assert_eq!(quality_frame_weights(&[-3.0, 0.0, 3.0]), [0.4, 1.0, 1.8]);

        let selected = (0..997).collect::<Vec<_>>();
        let shifts = selected
            .iter()
            .map(|&i| [(i % 13) as f64 / 8.0 - 1.0, (i % 17) as f64 / 8.0 - 1.0])
            .collect::<Vec<_>>();
        let scores = selected
            .iter()
            .map(|&i| ((i % 9) as f64 - 4.0) / 2.0)
            .collect::<Vec<_>>();
        let sampled = recommend_drizzle_params(
            &shifts,
            &selected,
            true,
            &KernelRecommendationOptions {
                quality_scores: Some(&scores),
                ..Default::default()
            },
        )?;
        assert_metrics(
            &sampled,
            0.45,
            0.12162540767897068,
            0.8068362892226423,
            1e-12,
        );
        Ok(())
    }

    fn dataset(n: usize, h: usize, w: usize, mode: TargetMode) -> CoreResult<ExtractedDataset> {
        Ok(ExtractedDataset {
            source_path: "synthetic".into(),
            mode,
            is_color: true,
            bayer_pattern: BayerPattern::Rggb,
            crop_size: h.max(w),
            raw_max: 255.0,
            frame_names: (0..n).map(|frame| frame.to_string()).collect(),
            crops: MonoStack::F32(Tensor3::zeros(n, h, w)?),
            rgb_crops: None,
            origins: vec![[0, 0]; n],
            centroids: vec![[w as f64 / 2.0, h as f64 / 2.0]; n],
            timestamps_sec: (0..n).map(|frame| frame as f64 / 30.0).collect(),
            fluxes: vec![],
            peaks: vec![],
            sharp_raw: vec![],
            sharp_norm: vec![],
            lap_norm: vec![],
            included: vec![true; n],
            exclude_reasons: vec![],
            bg_vals: vec![],
            static_masks: None,
            static_centers: vec![],
            sensor_width: w,
            sensor_height: h,
            crop_h: h,
            crop_w: w,
            rgb_bg_vals: None,
        })
    }

    fn alignment(dataset: &ExtractedDataset, lunar: Option<LunarAPData>) -> AlignmentResult {
        AlignmentResult {
            shifts_xy: dataset.centroids.clone(),
            quality_score: vec![0.0; dataset.len()],
            alphas: vec![],
            q_sharp: vec![],
            nrmse: vec![],
            rgb_offsets_2x: [[0.0; 2]; 3],
            rgb_scales: [1.0; 3],
            reference_model: Array3::zeros((1, 1, 1)),
            lunar_ap: lunar,
        }
    }

    fn lunar_data(centers: Vec<[f64; 2]>, n: usize, size: usize) -> LunarAPData {
        let aps = centers.len();
        LunarAPData {
            ap_centers: centers,
            ap_size: size,
            ap_shifts: Array3::zeros((aps, n, 2)),
            ap_quality: Array2::from_shape_fn((aps, n), |(_, frame)| (2 * frame + 1) as f64),
            ap_valid: Array2::from_elem((aps, n), true),
            ref_frame_idx: 0,
            has_texture: vec![true; aps],
            is_sky: None,
        }
    }

    #[test]
    fn lunar_kernel_considers_complementary_phases_and_output_crop() -> CoreResult<()> {
        let mut dataset = dataset(32, 128, 224, TargetMode::Lunar)?;
        for (center, phase) in dataset
            .centroids
            .iter_mut()
            .zip(phase_grid([-1.0, -0.5, 0.0, 0.5]))
        {
            for axis in 0..2 {
                center[axis] += phase[axis];
            }
        }
        let mut aps = lunar_data(vec![[48.0, 64.0], [176.0, 64.0]], 32, 48);
        aps.ap_quality = Array2::from_shape_fn(
            (2, 32),
            |(ap, frame)| if ap == frame / 16 { 1.0 } else { 0.95 },
        );
        let mut alignment = alignment(&dataset, Some(aps));
        let indices = (0..32).collect::<Vec<_>>();
        let build = |alignment: &AlignmentResult| {
            build_lunar_sampling_plan(
                &dataset,
                alignment,
                &indices,
                true,
                dataset.bayer_pattern,
                2.0,
                &LunarSamplingOptions {
                    keep_frac: Some(0.5),
                    ..Default::default()
                },
            )
        };
        let plan = build(&alignment)?;
        let rec = recommend_lunar_drizzle_params(&plan, KernelKind::Gaussian, None, true, None)?;
        assert_metrics(&rec, 0.35, 0.012478360906243324, 0.9759273529052734, 1e-6);
        assert!(rec.reason.contains("2 个 AP"));
        let keep = recommend_keep_pct(
            &dataset,
            &alignment,
            true,
            dataset.bayer_pattern,
            &KeepRecommendationOptions::default(),
        )?;
        assert_eq!(
            (keep.keep_pct, keep.est_frames, keep.est_param),
            (100, 32, 0.55)
        );

        let aps = alignment.lunar_ap.as_mut().expect("lunar fixture");
        aps.ap_centers = vec![[112.0, 64.0], [24.0, 64.0]];
        for frame in 0..16 {
            aps.ap_quality[(1, frame)] = 0.50;
        }
        let plan = build(&alignment)?;
        let full = recommend_lunar_drizzle_params(&plan, KernelKind::Gaussian, None, true, None)?;
        let cropped = recommend_lunar_drizzle_params(
            &plan,
            KernelKind::Gaussian,
            Some([64, 64]),
            true,
            None,
        )?;
        assert_metrics(&full, 0.70, 0.14730130089446902, 0.6901752352714539, 1e-6);
        assert_metrics(
            &cropped,
            0.35,
            0.012478360906243324,
            0.9759273529052734,
            1e-6,
        );
        assert!(cropped.reason.contains("1 个 AP"));
        Ok(())
    }

    #[test]
    fn weighted_lunar_phase_coverage_matches_python_for_mono_and_bayer() -> CoreResult<()> {
        let dataset = dataset(40, 64, 64, TargetMode::Lunar)?;
        let mut alignment = alignment(&dataset, Some(lunar_data(vec![[32.0; 2]], 40, 48)));
        for (shift, varied) in alignment
            .shifts_xy
            .iter_mut()
            .zip(varied_shifts(dataset.len()))
        {
            shift[0] += varied[0] * 0.5;
            shift[1] += varied[1] * 0.5;
        }
        let indices = (0..40).collect::<Vec<_>>();
        let cases = [
            (
                false,
                KernelKind::Gaussian,
                0.30,
                0.01961560733616352,
                0.9628307223320007,
            ),
            (
                false,
                KernelKind::Square,
                0.55,
                0.056454043835401535,
                0.8905605673789978,
            ),
            (
                true,
                KernelKind::Gaussian,
                0.55,
                0.2874235212802887,
                0.5120660066604614,
            ),
            (
                true,
                KernelKind::Square,
                1.15,
                0.6426475644111633,
                0.12827004492282867,
            ),
        ];
        for (is_color, kernel, param, cv, minimum) in cases {
            let plan = build_lunar_sampling_plan(
                &dataset,
                &alignment,
                &indices,
                is_color,
                BayerPattern::Grbg,
                2.0,
                &LunarSamplingOptions {
                    use_quality_weights: true,
                    ..Default::default()
                },
            )?;
            let rec = recommend_lunar_drizzle_params(&plan, kernel, None, true, None)?;
            assert_metrics(&rec, param, cv, minimum, 1e-6);
        }
        Ok(())
    }

    #[test]
    fn lunar_kernel_checks_transformed_output_lattice() -> CoreResult<()> {
        let mut dataset = dataset(40, 192, 192, TargetMode::Lunar)?;
        dataset.timestamps_sec = (0..40).map(|i| i as f64 * (120.0 / 39.0)).collect();
        let cases = [
            (
                KernelKind::Square,
                1.0,
                1.0,
                1.50,
                0.1870933473110199,
                0.0,
                "检出空洞",
            ),
            (
                KernelKind::Gaussian,
                1.0,
                1.0,
                0.60,
                0.09677832573652267,
                0.8596280813217163,
                "消旋后 AP 内区覆盖通过",
            ),
            (
                KernelKind::Gaussian,
                5.0,
                1.0,
                0.45,
                0.08419036120176315,
                0.8455949425697327,
                "消旋后 AP 内区覆盖通过",
            ),
            (
                KernelKind::Gaussian,
                0.0,
                1.006,
                0.70,
                0.16319245100021362,
                0.6901752948760986,
                "色差校正后 AP 内区覆盖通过",
            ),
            (
                KernelKind::Gaussian,
                5.0,
                1.006,
                0.40,
                0.10669054090976715,
                0.7937902808189392,
                "消旋后 AP 内区覆盖通过",
            ),
        ];
        for (kernel, rate, magnification, param, cv, minimum, reason) in cases {
            let mut alignment = alignment(&dataset, Some(lunar_data(vec![[96.0; 2]], 40, 128)));
            alignment.rgb_scales = [magnification, 1.0, 2.0 - magnification];
            for (shift, t) in alignment.shifts_xy.iter_mut().zip(&dataset.timestamps_sec) {
                let angle = (-(rate / 60.0) * (t - 60.0)).to_radians();
                let (s, c) = angle.sin_cos();
                shift[0] += 39.0 - c * 39.0 - s * 51.0;
                shift[1] += 51.0 + s * 39.0 - c * 51.0;
            }
            let plan = build_lunar_sampling_plan(
                &dataset,
                &alignment,
                &(0..40).collect::<Vec<_>>(),
                true,
                dataset.bayer_pattern,
                2.0,
                &LunarSamplingOptions {
                    derot_rate_deg_per_min: rate,
                    ..Default::default()
                },
            )?;
            let rec = recommend_lunar_drizzle_params(&plan, kernel, None, true, None)?;
            assert_metrics(&rec, param, cv, minimum, 1e-6);
            assert!(rec.reason.contains(reason), "{rec:?}");
        }
        Ok(())
    }

    #[test]
    fn compact_transit_keep_rejects_blurry_outlier() -> CoreResult<()> {
        let dataset = dataset(16, 64, 64, TargetMode::Transit)?;
        let mut alignment = alignment(&dataset, None);
        // NumPy default_rng(11).uniform(0, 2, (16, 2)).
        alignment.shifts_xy = vec![
            [0.25714040553839923, 0.9985557248802299],
            [1.202996715246715, 0.05737801674388909],
            [0.29585216915491186, 1.856422045920739],
            [0.14084115230839367, 0.25954789879859597],
            [1.8966569065835501, 1.2437671855927657],
            [0.737986247459582, 1.0227800436065253],
            [1.3256859050335985, 0.5506176315222586],
            [0.2759361457339107, 1.5760791890079837],
            [1.3407211682049676, 1.0247646269663209],
            [1.6334728719393161, 1.0981505377400527],
            [1.961827278594611, 0.40901892266008977],
            [1.1074607257304556, 0.9672493938467754],
            [0.7065497101208962, 1.183190607898087],
            [0.4706024633351611, 1.604405367556967],
            [1.7346671036848293, 0.25751934245570207],
            [0.9341464134765423, 0.5542897850674087],
        ];
        alignment.quality_score = (0..16).map(|i| 1.0 - i as f64 * (1.4 / 15.0)).collect();
        alignment.quality_score[15] = -3.0;
        let rec = recommend_keep_pct(
            &dataset,
            &alignment,
            true,
            dataset.bayer_pattern,
            &KeepRecommendationOptions::default(),
        )?;
        assert_eq!(
            (rec.keep_pct, rec.est_frames, rec.est_param),
            (94, 15, 0.55)
        );
        Ok(())
    }

    #[test]
    fn lunar_keep_counts_only_visible_ap_frames() -> CoreResult<()> {
        let dataset = dataset(150, 64, 64, TargetMode::Lunar)?;
        let mut lunar = lunar_data(vec![[32.0; 2]], 150, 48);
        lunar.ap_valid = Array2::from_shape_fn((1, 150), |(_, i)| i < 20);
        lunar.ap_quality = Array2::from_shape_fn((1, 150), |(_, i)| 1.5 - i as f64 / 38.0);
        let mut alignment = alignment(&dataset, Some(lunar));
        for (center, phase) in alignment
            .shifts_xy
            .iter_mut()
            .zip(phase_grid([-1.0, -0.5, 0.0, 0.5]).into_iter().cycle())
        {
            for axis in 0..2 {
                center[axis] += phase[axis];
            }
        }
        let options = KeepRecommendationOptions::default();
        let rec = recommend_keep_pct(&dataset, &alignment, true, dataset.bayer_pattern, &options)?;
        let plan = build_lunar_sampling_plan(
            &dataset,
            &alignment,
            &(0..150).collect::<Vec<_>>(),
            true,
            dataset.bayer_pattern,
            2.0,
            &LunarSamplingOptions {
                keep_frac: Some(f64::from(rec.keep_pct) / 100.0),
                ..Default::default()
            },
        )?;
        assert_eq!(rec.est_frames, plan.aps[0].indices.len());
        let lunar = alignment.lunar_ap.as_mut().expect("lunar fixture");
        for i in 20..150 {
            lunar.ap_quality[(0, i)] = 1000.0;
        }
        assert_eq!(
            recommend_keep_pct(&dataset, &alignment, true, dataset.bayer_pattern, &options)?,
            rec
        );
        Ok(())
    }

    fn varied_shifts(count: usize) -> Vec<[f64; 2]> {
        (0..count)
            .map(|i| [(i * 17 % 149) as f64 / 75.0, (i * 23 % 151) as f64 / 76.0])
            .collect()
    }

    #[test]
    fn planetary_keep_balances_quality_and_coverage() -> CoreResult<()> {
        let dataset = dataset(200, 64, 64, TargetMode::Planet)?;
        let mut alignment = alignment(&dataset, None);
        alignment.shifts_xy = varied_shifts(dataset.len());
        alignment.quality_score = (0..200).map(|i| 1.8 - i as f64 * (4.3 / 199.0)).collect();
        let rec = recommend_keep_pct(
            &dataset,
            &alignment,
            true,
            BayerPattern::Rggb,
            &KeepRecommendationOptions::default(),
        )?;
        assert_eq!(
            (rec.keep_pct, rec.est_frames, rec.est_param),
            (50, 100, 0.35)
        );
        Ok(())
    }

    #[test]
    fn lunar_keep_reduces_frame_budget_when_quality_declines() -> CoreResult<()> {
        let mut dataset = dataset(150, 64, 64, TargetMode::Lunar)?;
        dataset.sensor_width = 728;
        dataset.sensor_height = 512;
        let mut lunar = lunar_data(vec![[32.0; 2]], 150, 48);
        for i in 0..150 {
            lunar.ap_quality[(0, i)] = 1.3 - i as f64 * (2.2 / 149.0);
        }
        let mut alignment = alignment(&dataset, Some(lunar));
        alignment.shifts_xy = varied_shifts(dataset.len());
        alignment.rgb_scales = [1.004, 1.0, 0.996];
        let options = KeepRecommendationOptions::default();
        let run = |alignment: &AlignmentResult| {
            recommend_keep_pct(&dataset, alignment, true, BayerPattern::Grbg, &options)
        };
        let flat = run(&alignment)?;
        assert_eq!(
            (flat.keep_pct, flat.est_frames, flat.est_param),
            (50, 75, 0.35)
        );
        assert_eq!(run(&alignment)?, flat);
        let lunar = alignment.lunar_ap.as_mut().expect("lunar fixture");
        for i in 0..150 {
            lunar.ap_quality[(0, i)] = if i < 36 {
                2.2 - i as f64 * (1.4 / 35.0)
            } else {
                0.3 - (i - 36) as f64 * (1.3 / 113.0)
            };
        }
        let steep = run(&alignment)?;
        assert_eq!(
            (steep.keep_pct, steep.est_frames, steep.est_param),
            (25, 38, 0.35)
        );
        Ok(())
    }

    #[test]
    fn empty_frames_and_cancellation() -> CoreResult<()> {
        let mut dataset = dataset(1, 32, 32, TargetMode::Planet)?;
        let alignment = alignment(&dataset, None);
        let mut options = KeepRecommendationOptions {
            preferred_kernel: KernelKind::Square,
            cancel_flag: Some(Arc::new(|| true)),
            ..Default::default()
        };
        let empty = recommend_drizzle_params(
            &[],
            &[],
            true,
            &KernelRecommendationOptions {
                preferred_kernel: KernelKind::Square,
                ..Default::default()
            },
        )?;
        assert_eq!(
            (empty.param, empty.est_cv, empty.min_rel_weight),
            (0.90, 0.0, 1.0)
        );
        assert!(matches!(
            recommend_keep_pct(&dataset, &alignment, true, dataset.bayer_pattern, &options),
            Err(CoreError::Interrupted)
        ));
        dataset.included[0] = false;
        options.cancel_flag = None;
        let rec = recommend_keep_pct(&dataset, &alignment, true, dataset.bayer_pattern, &options)?;
        assert_eq!((rec.keep_pct, rec.est_frames, rec.est_param), (50, 0, 0.90));
        Ok(())
    }
}
