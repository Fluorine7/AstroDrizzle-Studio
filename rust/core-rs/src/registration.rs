//! Subpixel registration and frame scoring in native crop coordinates.

use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::ops::Range;

use ndarray::{Array2, Array3, ArrayView2, Axis, s};
use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex64};

use crate::blas::{matmul_c_order, matmul_transposed_left, solve3};
use crate::numeric::{
    hanning, linspace_indices, median, pairwise_sum, percentile, phase_correlation_2d,
};
use crate::{
    CancelFlag, CoreError, CoreResult, ExtractedDataset, MonoStack, ProgressCallback, TargetMode,
    bayer_channel_slices, dilate_mask,
};

/// Lunar control points in the reference frame's top-down crop coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct LunarAPData {
    /// Reference crop centers in (x, y) order.
    pub ap_centers: Vec<[f64; 2]>,
    pub ap_size: usize,
    /// Local (dx, dy) after global alignment, indexed by (AP, frame, component).
    pub ap_shifts: Array3<f64>,
    pub ap_quality: Array2<f64>,
    /// True for included frames with any sensor overlap, including partial patches.
    pub ap_valid: Array2<bool>,
    pub ref_frame_idx: usize,
    pub has_texture: Vec<bool>,
    pub is_sky: Option<Vec<bool>>,
}

/// Frame-indexed results. Positions are top-down sensor coordinates in native pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentResult {
    pub shifts_xy: Vec<[f64; 2]>,
    pub alphas: Vec<f64>,
    pub q_sharp: Vec<f64>,
    pub nrmse: Vec<f64>,
    pub quality_score: Vec<f64>,
    /// R, G, B displacements relative to green in 2× output pixels.
    pub rgb_offsets_2x: [[f64; 2]; 3],
    /// Reference image in (y, x, channel) order, at 2× for compact targets and 1× for lunar.
    pub reference_model: Array3<f64>,
    pub lunar_ap: Option<LunarAPData>,
    /// Forward R, G, B magnification about the sensor center.
    pub rgb_scales: [f64; 3],
}

#[derive(Clone, Copy)]
struct Callbacks<'a> {
    progress: Option<&'a ProgressCallback>,
    cancel: Option<&'a CancelFlag>,
}

impl Callbacks<'_> {
    fn check(self) -> CoreResult<()> {
        if self.cancel.is_some_and(|cancel| cancel()) {
            return Err(CoreError::Interrupted);
        }
        Ok(())
    }

    fn report(self, percent: u8, message: &str) -> CoreResult<()> {
        self.check()?;
        if let Some(progress) = self.progress {
            progress(percent, message);
        }
        self.check()
    }
}

#[derive(Clone, Copy)]
struct Window {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Window {
    fn rows(self) -> Range<usize> {
        self.y..self.y + self.height
    }

    fn columns(self) -> Range<usize> {
        self.x..self.x + self.width
    }

    fn view<T>(self, image: ArrayView2<'_, T>) -> ArrayView2<'_, T> {
        image.slice_move(s![self.rows(), self.columns()])
    }
}

struct Frames<'a> {
    data: &'a ExtractedDataset,
    windows: Vec<Window>,
    width: usize,
    height: usize,
    channels: usize,
    channel_at: [[usize; 2]; 2],
    background_at: [[usize; 2]; 2],
}

impl<'a> Frames<'a> {
    fn new(data: &'a ExtractedDataset) -> Self {
        let (mut height, mut width) = (data.crop_h, data.crop_w);
        if data.mode != TargetMode::Lunar && (height != width || width > 256) {
            let size = (height.min(width) / 2 * 2).clamp(2, 224);
            (height, width) = (size, size);
        }
        let windows = data
            .centroids
            .iter()
            .zip(&data.origins)
            .map(|(center, origin)| Window {
                x: even_window_start(center[0] - f64::from(origin[0]), width, data.crop_w),
                y: even_window_start(center[1] - f64::from(origin[1]), height, data.crop_h),
                width,
                height,
            })
            .collect();
        let mut channel_at = [[0; 2]; 2];
        let mut background_at = [[0; 2]; 2];
        if data.is_color {
            let sites = bayer_channel_slices(data.bayer_pattern);
            for (slot, (y, x)) in [sites.red, sites.green1, sites.green2, sites.blue]
                .into_iter()
                .enumerate()
            {
                channel_at[y][x] = [0, 1, 1, 2][slot];
                background_at[y][x] = slot;
            }
        }
        Self {
            data,
            windows,
            width,
            height,
            channels: if data.is_color { 3 } else { 1 },
            channel_at,
            background_at,
        }
    }

    fn raw(&self, index: usize) -> CoreResult<ArrayView2<'_, f32>> {
        let MonoStack::F32(tensor) = &self.data.crops;
        Ok(self.windows[index].view(tensor.frame(index)?))
    }

    fn mask(&self, index: usize) -> CoreResult<Option<ArrayView2<'_, u8>>> {
        self.data
            .static_masks
            .as_ref()
            .map(|tensor| {
                tensor
                    .frame(index)
                    .map(|mask| self.windows[index].view(mask))
            })
            .transpose()
    }

    fn relative(&self, index: usize, center: [f64; 2]) -> [f64; 2] {
        let origin = self.data.origins[index];
        let window = self.windows[index];
        [
            center[0] - f64::from(origin[0]) - window.x as f64,
            center[1] - f64::from(origin[1]) - window.y as f64,
        ]
    }

    fn signal(&self, index: usize) -> CoreResult<Array2<f64>> {
        let raw = green(self, self.raw(index)?);
        let bg = &self.data.bg_vals[index];
        let level = if self.channels == 3 {
            (bg[1] + bg[2]) * 0.5
        } else {
            bg[0]
        } as f32;
        let mask = self.mask(index)?;
        Ok(Array2::from_shape_fn(raw.dim(), |(y, x)| {
            if valid(&mask, y, x) {
                f64::from(raw[(y, x)] - level)
            } else {
                0.0
            }
        }))
    }

    fn samples(
        &self,
        index: usize,
        roi: Window,
    ) -> CoreResult<impl Iterator<Item = Sample> + Clone + '_> {
        let raw = self.raw(index)?;
        let mask = self.mask(index)?;
        let bg = &self.data.bg_vals[index];
        Ok((0..roi.height * roi.width).map(move |i| {
            let (y, x) = (roi.y + i / roi.width, roi.x + i % roi.width);
            let sample_valid = valid(&mask, y, x);
            Sample {
                x,
                y,
                channel: self.channel_at[y & 1][x & 1],
                value: if sample_valid {
                    f64::from(raw[(y, x)]) - bg[self.background_at[y & 1][x & 1]]
                } else {
                    0.0
                },
                valid: sample_valid,
            }
        }))
    }

    fn fit_window(&self) -> Window {
        let (height, width) = (self.height, self.width);
        if self.data.mode == TargetMode::Planet && height == width && height >= 96 {
            let side = (height / 4 * 2).clamp(56, 192).min(height - 8);
            let start = (height - side) / 4 * 2;
            Window {
                x: start,
                y: start,
                width: side,
                height: side,
            }
        } else {
            let pad = usize::from(height.min(width) > 8) * 4;
            Window {
                x: pad,
                y: pad,
                width: width - 2 * pad,
                height: height - 2 * pad,
            }
        }
    }
}

fn even_window_start(center: f64, side: usize, full: usize) -> usize {
    let last = (full - side) / 2;
    let start = ((center - (side / 2) as f64) / 2.0).round_ties_even();
    (start as usize).min(last) * 2
}

fn valid(mask: &Option<ArrayView2<'_, u8>>, y: usize, x: usize) -> bool {
    mask.as_ref().is_none_or(|mask| mask[(y, x)] != 0)
}

fn green(frames: &Frames<'_>, raw: ArrayView2<'_, f32>) -> Array2<f32> {
    if frames.channels == 1 {
        return raw.to_owned();
    }
    let (height, width) = raw.dim();
    Array2::from_shape_fn((height, width), |(y, x)| {
        if frames.channel_at[y & 1][x & 1] == 1 {
            raw[(y, x)]
        } else {
            0.25 * (raw[(y.saturating_sub(1), x)]
                + raw[((y + 1).min(height - 1), x)]
                + raw[(y, x.saturating_sub(1))]
                + raw[(y, (x + 1).min(width - 1))])
        }
    })
}

/// Align and score the included frames. Use an AP size of zero for automatic lunar sizing.
///
/// RGB input already has a monochrome tracking plane in the extracted dataset. The
/// Bayer flag selects native CFA registration and is read from the dataset.
pub fn align_and_score(
    dataset: &ExtractedDataset,
    ap_size: usize,
    progress_cb: Option<&ProgressCallback>,
    cancel_flag: Option<&CancelFlag>,
) -> CoreResult<AlignmentResult> {
    let callbacks = Callbacks {
        progress: progress_cb,
        cancel: cancel_flag,
    };
    callbacks.check()?;
    let n = dataset.len();
    let MonoStack::F32(crops) = &dataset.crops;
    let expected = [n, dataset.crop_h, dataset.crop_w];
    if dataset.crop_h < 2
        || dataset.crop_w < 2
        || crops.shape() != expected
        || dataset
            .static_masks
            .as_ref()
            .is_some_and(|mask| mask.shape() != expected)
        || [
            dataset.centroids.len(),
            dataset.fluxes.len(),
            dataset.bg_vals.len(),
            dataset.included.len(),
            dataset.lap_norm.len(),
        ]
        .into_iter()
        .any(|len| len != n)
        || !dataset.raw_max.is_finite()
        || dataset.raw_max <= 0.0
        || dataset
            .centroids
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        || dataset
            .fluxes
            .iter()
            .chain(&dataset.lap_norm)
            .any(|value| !value.is_finite())
        || dataset.bg_vals.iter().any(|row| {
            let channels = if dataset.is_color { 4 } else { 1 };
            row.len() < channels || row[..channels].iter().any(|value| !value.is_finite())
        })
    {
        return Err(CoreError::invalid_data(
            "invalid extracted dataset for registration",
        ));
    }
    let included: Vec<_> = (0..n).filter(|&k| dataset.included[k]).collect();
    if included.is_empty() {
        return Err(CoreError::invalid_data(
            "没有有效帧可供配准，请先检查提取设置或恢复有效帧",
        ));
    }
    let frames = Frames::new(dataset);
    if dataset.mode == TargetMode::Lunar {
        lunar(&frames, &included, ap_size, callbacks)
    } else {
        compact(&frames, &included, callbacks)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    x: usize,
    y: usize,
    channel: usize,
    value: f64,
    valid: bool,
}

fn members(indices: &[usize], limit: usize) -> Vec<usize> {
    linspace_indices(indices.len(), indices.len().min(limit))
        .into_iter()
        .map(|j| indices[j])
        .collect()
}

fn sample(image: ArrayView2<'_, f64>, y: f64, x: f64) -> f64 {
    // Coordinates from the registration transforms can cross the image edge.
    let y = y.clamp(0.0, (image.nrows() - 1) as f64);
    let x = x.clamp(0.0, (image.ncols() - 1) as f64);
    let (y0, x0) = (y as usize, x as usize);
    let (y1, x1) = (
        (y0 + 1).min(image.nrows() - 1),
        (x0 + 1).min(image.ncols() - 1),
    );
    let (wy, wx) = (y - y0 as f64, x - x0 as f64);
    (1.0 - wy) * (1.0 - wx) * image[(y0, x0)]
        + (1.0 - wy) * wx * image[(y0, x1)]
        + wy * (1.0 - wx) * image[(y1, x0)]
        + wy * wx * image[(y1, x1)]
}

fn centered(signal: ArrayView2<'_, f64>, center: [f64; 2]) -> Array2<f64> {
    let (h, w) = signal.dim();
    Array2::from_shape_fn((h, w), |(y, x)| {
        let sy = y as f64 - h as f64 * 0.5 + center[1];
        let sx = x as f64 - w as f64 * 0.5 + center[0];
        if sy >= 0.0 && sx >= 0.0 && sy <= (h - 1) as f64 && sx <= (w - 1) as f64 {
            sample(signal, sy, sx)
        } else {
            0.0
        }
    })
}

fn best_frame(indices: &[usize], sharpness: &[f64]) -> usize {
    indices
        .iter()
        .copied()
        .reduce(|best, k| {
            if sharpness[k] > sharpness[best] {
                k
            } else {
                best
            }
        })
        .unwrap_or_default()
}

fn robust_params(values: &[f64]) -> (f64, f64) {
    let iqr = percentile(values, 0.75) - percentile(values, 0.25);
    let scale = if iqr > 1e-9 {
        iqr
    } else {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64)
            .sqrt()
            .max(1e-9)
    };
    (median(values), scale)
}

fn robust_z(values: &[f64], indices: &[usize]) -> Vec<f64> {
    let subset: Vec<_> = indices.iter().map(|&k| values[k]).collect();
    let (center, scale) = robust_params(&subset);
    values
        .iter()
        .map(|value| (value - center) / scale)
        .collect()
}

fn normalize_alphas(alphas: &mut [f64], included: &[usize]) {
    let norm = median(&included.iter().map(|&k| alphas[k]).collect::<Vec<_>>()).max(1e-3);
    for value in alphas {
        *value /= norm;
    }
}

fn drop_weights(center: f64, half: f64, size: usize) -> [(usize, f64); 3] {
    let base = center.round() as isize;
    std::array::from_fn(|j| {
        let index = base.saturating_add(j as isize - 1);
        if index < 0 || index >= size as isize {
            return (0, 0.0);
        }
        let pixel = index as f64;
        (
            index as usize,
            ((center + half).min(pixel + 0.5) - (center - half).max(pixel - 0.5)).max(0.0),
        )
    })
}

fn drizzle_model(
    frames: &Frames<'_>,
    shifts: &[[f64; 2]],
    alphas: &[f64],
    indices: &[usize],
    size: usize,
    pixfrac: f64,
    callbacks: Callbacks<'_>,
) -> CoreResult<Array3<f64>> {
    let shape = (size, size, frames.channels);
    let mut sum = Array3::zeros(shape);
    let mut weight = Array3::<f64>::zeros(shape);
    let half_drop = 0.5 * 2.0 * pixfrac;
    for &k in indices {
        callbacks.check()?;
        let raw = frames.raw(k)?;
        let mask = frames.mask(k)?;
        let background = &frames.data.bg_vals[k];
        let [cx, cy] = frames.relative(k, shifts[k]);
        let x_weights: Vec<_> = (0..frames.width)
            .map(|x| drop_weights(2.0 * (x as f64 - cx) + size as f64 * 0.5, half_drop, size))
            .collect();
        let y_weights: Vec<_> = (0..frames.height)
            .map(|y| drop_weights(2.0 * (y as f64 - cy) + size as f64 * 0.5, half_drop, size))
            .collect();
        let mut x_matrix = Array2::<f64>::zeros((frames.width, size));
        for (source, weights) in x_weights.iter().enumerate() {
            for &(target, weight) in weights {
                x_matrix[(source, target)] = weight;
            }
        }
        let mut y_matrix = Array2::<f64>::zeros((frames.height, size));
        for (source, weights) in y_weights.iter().enumerate() {
            for &(target, weight) in weights {
                y_matrix[(source, target)] = weight;
            }
        }
        let alpha = alphas[k].max(1e-3);
        for channel in 0..frames.channels {
            let mut values = Array2::<f64>::zeros((frames.height, frames.width));
            let mut masks = Array2::<f64>::zeros((frames.height, frames.width));
            for y in 0..frames.height {
                for x in 0..frames.width {
                    let source_channel = if frames.channels > 1 {
                        frames.channel_at[y & 1][x & 1]
                    } else {
                        0
                    };
                    if frames.channels > 1 && source_channel != channel {
                        continue;
                    }
                    let pixel_mask = mask.as_ref().is_none_or(|mask| mask[(y, x)] != 0);
                    if pixel_mask {
                        let bg = background[frames.background_at[y & 1][x & 1]];
                        values[(y, x)] = (f64::from(raw[(y, x)]) - bg) / alpha;
                        masks[(y, x)] = 1.0;
                    }
                }
            }
            // Python's left-associative expression is `(Oy.T @ image) @ Ox`.
            // Keep the same multiplication grouping because the iterative alignment
            // amplifies floating-point rounding differences.
            let vertical_values = matmul_transposed_left(y_matrix.view(), values.view());
            let channel_values = matmul_c_order(vertical_values.view(), x_matrix.view());
            let vertical_mask = matmul_transposed_left(y_matrix.view(), masks.view());
            let channel_weights = matmul_c_order(vertical_mask.view(), x_matrix.view());
            for ty in 0..size {
                for tx in 0..size {
                    sum[(ty, tx, channel)] += channel_values[(ty, tx)];
                    weight[(ty, tx, channel)] += channel_weights[(ty, tx)];
                }
            }
        }
    }
    sum.zip_mut_with(&weight, |value, &w| {
        *value = if w > 1e-12 { *value / w } else { 0.0 }
    });
    Ok(sum)
}

fn derivative(index: usize, len: usize) -> (usize, usize, f64) {
    let low = index.saturating_sub(1);
    let high = (index + 1).min(len - 1);
    (
        low,
        high,
        if index == 0 || index + 1 == len {
            1.0
        } else {
            0.5
        },
    )
}

fn gradients(image: ArrayView2<'_, f64>) -> [Array2<f64>; 2] {
    let (h, w) = image.dim();
    [
        Array2::from_shape_fn((h, w), |(y, x)| {
            let (low, high, factor) = derivative(x, w);
            factor * (image[(y, high)] - image[(y, low)])
        }),
        Array2::from_shape_fn((h, w), |(y, x)| {
            let (low, high, factor) = derivative(y, h);
            factor * (image[(high, x)] - image[(low, x)])
        }),
    ]
}

#[derive(Default)]
struct LeastSquares {
    normal: [[f64; 3]; 3],
    rhs: [f64; 3],
}

impl LeastSquares {
    fn add(&mut self, jac: [f64; 3], error: f64, weight: f64) {
        for (i, value) in jac.iter().enumerate() {
            let weighted = weight * value;
            self.rhs[i] += weighted * error;
            for (j, other) in jac.iter().enumerate().skip(i) {
                self.normal[i][j] += weighted * other;
            }
        }
    }
}

fn fit_step(
    samples: impl Iterator<Item = Sample>,
    center: [f64; 2],
    alpha: f64,
    channels: &[ArrayView2<'_, f64>],
    gradient: &[[Array2<f64>; 2]],
    raw_max: f64,
) -> [f64; 3] {
    let half = channels[0].nrows() as f64 * 0.5;
    let mut products: [Vec<f64>; 9] = std::array::from_fn(|_| Vec::new());
    for point in samples {
        if !point.valid {
            for product in &mut products {
                product.push(0.0);
            }
            continue;
        }
        let y = (point.y as f64 - center[1]) * 2.0 + half;
        let x = (point.x as f64 - center[0]) * 2.0 + half;
        let c = point.channel;
        let pred = sample(channels[c], y, x);
        let jac = [
            alpha * (-2.0 * sample(gradient[c][0].view(), y, x)),
            alpha * (-2.0 * sample(gradient[c][1].view(), y, x)),
            pred,
        ];
        let residual = point.value - alpha * pred;
        let limit = 2.0 * (0.05 * raw_max).max(0.28 * pred.abs());
        let weight = if residual.abs() > limit {
            limit / residual.abs().max(1e-9)
        } else {
            1.0
        };
        products[0].push(weight * jac[0] * jac[0]);
        products[1].push(weight * jac[0] * jac[1]);
        products[2].push(weight * jac[0] * jac[2]);
        products[3].push(weight * jac[1] * jac[1]);
        products[4].push(weight * jac[1] * jac[2]);
        products[5].push(weight * jac[2] * jac[2]);
        products[6].push(weight * jac[0] * residual);
        products[7].push(weight * jac[1] * residual);
        products[8].push(weight * jac[2] * residual);
    }
    let normal = [
        [
            pairwise_sum(&products[0]) + 1e-6,
            pairwise_sum(&products[1]),
            pairwise_sum(&products[2]),
        ],
        [
            pairwise_sum(&products[1]),
            pairwise_sum(&products[3]) + 1e-6,
            pairwise_sum(&products[4]),
        ],
        [
            pairwise_sum(&products[2]),
            pairwise_sum(&products[4]),
            pairwise_sum(&products[5]) + 1e-6,
        ],
    ];
    let rhs = [
        pairwise_sum(&products[6]),
        pairwise_sum(&products[7]),
        pairwise_sum(&products[8]),
    ];
    let [dx, dy, da] = solve3(normal, rhs);
    [
        dx.clamp(-0.8, 0.8),
        dy.clamp(-0.8, 0.8),
        da.clamp(-0.2, 0.2),
    ]
}

fn refine_compact(
    frames: &Frames<'_>,
    model: &Array3<f64>,
    included: &[usize],
    shifts: &mut [[f64; 2]],
    alphas: &mut [f64],
    callbacks: Callbacks<'_>,
) -> CoreResult<f64> {
    let channels: Vec<_> = model.axis_iter(Axis(2)).collect();
    let gradient: Vec<_> = channels.iter().map(|&channel| gradients(channel)).collect();
    let roi = frames.fit_window();
    let mut max_move: f64 = 0.0;
    for batch in included.chunks(500) {
        callbacks.check()?;
        let samples = batch
            .par_iter()
            .map(|&k| frames.samples(k, roi))
            .collect::<CoreResult<Vec<_>>>()?;
        let mut states: Vec<_> = batch
            .iter()
            .map(|&k| (frames.relative(k, shifts[k]), alphas[k]))
            .collect();
        for _ in 0..3 {
            callbacks.check()?;
            let step = states
                .par_iter_mut()
                .zip(&samples)
                .map(|((center, alpha), samples)| {
                    let [dx, dy, da] = fit_step(
                        samples.clone(),
                        *center,
                        *alpha,
                        &channels,
                        &gradient,
                        frames.data.raw_max,
                    );
                    center[0] += dx;
                    center[1] += dy;
                    *alpha = (*alpha + da).clamp(0.25, 3.0);
                    dx.abs().max(dy.abs())
                })
                .reduce(|| 0.0, f64::max);
            if step < 1e-3 {
                break;
            }
        }
        for (&k, (center, alpha)) in batch.iter().zip(states) {
            let origin = frames.data.origins[k];
            let window = frames.windows[k];
            let next = [
                f64::from(origin[0]) + window.x as f64 + center[0],
                f64::from(origin[1]) + window.y as f64 + center[1],
            ];
            max_move = max_move
                .max((next[0] - shifts[k][0]).abs())
                .max((next[1] - shifts[k][1]).abs());
            shifts[k] = next;
            alphas[k] = alpha;
        }
    }
    Ok(max_move)
}

fn blur(image: ArrayView2<'_, f64>) -> Array2<f64> {
    let (h, w) = image.dim();
    let radius = 7;
    let mut kernel: Vec<_> = (-radius..=radius)
        .map(|i| (-0.5 * (f64::from(i) / 2.2).powi(2)).exp())
        .collect();
    let norm = kernel.iter().sum::<f64>();
    kernel.iter_mut().for_each(|v| *v /= norm);
    let coord = |i: usize, j: usize, size: usize| {
        (i as isize + j as isize - radius as isize).clamp(0, size as isize - 1) as usize
    };
    let vertical = Array2::from_shape_fn((h, w), |(y, x)| {
        kernel
            .iter()
            .enumerate()
            .map(|(i, weight)| weight * image[(coord(y, i, h), x)])
            .sum::<f64>()
    });
    Array2::from_shape_fn((h, w), |(y, x)| {
        kernel
            .iter()
            .enumerate()
            .map(|(i, weight)| weight * vertical[(y, coord(x, i, w))])
            .sum()
    })
}

fn compact_quality(
    frames: &Frames<'_>,
    shifts: &[[f64; 2]],
    alphas: &[f64],
    model: &Array3<f64>,
    callbacks: Callbacks<'_>,
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    let channels: Vec<_> = model.axis_iter(Axis(2)).collect();
    let details: Vec<_> = channels.iter().map(|&p| &p - &blur(p)).collect();
    let roi = frames.fit_window();
    let threshold = (0.015 * frames.data.raw_max).max(4.0);
    let mut quality = Vec::with_capacity(shifts.len());
    let mut nrmse = Vec::with_capacity(shifts.len());
    let half = model.dim().0 as f64 * 0.5;
    for range in (0..shifts.len()).step_by(32) {
        callbacks.check()?;
        let values = (range..(range + 32).min(shifts.len()))
            .into_par_iter()
            .map(|k| {
                let [cx, cy] = frames.relative(k, shifts[k]);
                let alpha = alphas[k].max(1e-3);
                let (mut numerator, mut denominator, mut error, mut signal) = (0.0, 0.0, 0.0, 0.0);
                for point in frames.samples(k, roi)? {
                    if !point.valid {
                        continue;
                    }
                    let y = (point.y as f64 - cy) * 2.0 + half;
                    let x = (point.x as f64 - cx) * 2.0 + half;
                    let pred = sample(channels[point.channel], y, x);
                    let high = sample(details[point.channel].view(), y, x);
                    let value = point.value / alpha;
                    numerator += value * high;
                    denominator += high * high;
                    if pred > threshold {
                        error += (value - pred).powi(2);
                        signal += pred * pred;
                    }
                }
                Ok::<_, CoreError>((
                    numerator / (denominator + 1e-12),
                    (error / (signal + 1e-12)).sqrt(),
                ))
            })
            .collect::<CoreResult<Vec<_>>>()?;
        for (q, r) in values {
            quality.push(q);
            nrmse.push(r);
        }
    }
    Ok((quality, nrmse))
}

fn compact(
    frames: &Frames<'_>,
    included: &[usize],
    callbacks: Callbacks<'_>,
) -> CoreResult<AlignmentResult> {
    let data = frames.data;
    let mut shifts = data.centroids.clone();
    let mut fft = FftPlanner::new();
    if data.mode == TargetMode::Transit {
        callbacks.report(8, "凌过模式：匹配完整目标轮廓")?;
        seed_transit(frames, included, &mut shifts, &mut fft, callbacks)?;
    }
    let flux = median(&included.iter().map(|&k| data.fluxes[k]).collect::<Vec<_>>()).max(1.0);
    let mut alphas: Vec<_> = data
        .fluxes
        .iter()
        .map(|v| (v / flux).clamp(0.25, 3.0))
        .collect();
    let size_hint = if data.mode == TargetMode::Planet && frames.width >= 96 {
        frames.fit_window().width
    } else {
        frames.width.max(frames.height)
    };
    let size = ((size_hint * 2 + 32) / 16 * 16).clamp(160, 512);
    let early = members(included, 700);
    let late = members(included, 1500);
    let threshold = (0.015 * data.raw_max).max(4.0);
    for pass in 0..6 {
        let (indices, pixfrac) = match pass {
            0..=1 => (&early, 0.85),
            2..=3 => (&late, 0.72),
            _ => (&late, 0.65),
        };
        let model = drizzle_model(frames, &shifts, &alphas, indices, size, pixfrac, callbacks)?;
        let movement = refine_compact(
            frames,
            &model,
            included,
            &mut shifts,
            &mut alphas,
            callbacks,
        )?;
        let mut values = Vec::new();
        let mut x_products = Vec::new();
        let mut y_products = Vec::new();
        for ((y, x), pixel) in model
            .lanes(Axis(2))
            .into_iter()
            .enumerate()
            .map(|(i, p)| ((i / size, i % size), p))
        {
            let lum = pixel.sum() / frames.channels as f64;
            if lum > threshold {
                values.push(lum);
                x_products.push(lum * x as f64);
                y_products.push(lum * y as f64);
            }
        }
        let sum = pairwise_sum(&values);
        let x_sum = pairwise_sum(&x_products);
        let y_sum = pairwise_sum(&y_products);
        if sum > 0.0 {
            let dx = (x_sum / sum - size as f64 * 0.5) * 0.5;
            let dy = (y_sum / sum - size as f64 * 0.5) * 0.5;
            for &k in included {
                shifts[k][0] += dx;
                shifts[k][1] += dy;
            }
        }
        normalize_alphas(&mut alphas, included);
        callbacks.report(
            10 + (65 * (pass + 1) / 6) as u8,
            &format!(
                "亚像素迭代配准第 {}/6 轮，最大更新 {movement:.4} px",
                pass + 1
            ),
        )?;
        if movement < 0.008 && pass >= 3 {
            break;
        }
    }
    if data.mode == TargetMode::Transit && included.len() >= 3 {
        callbacks.report(78, "检验凌过共有结构精修")?;
        refine_transit(frames, included, &mut shifts, &mut fft, callbacks)?;
    }
    callbacks.report(80, "构建参考模型并计算锐度评分")?;
    let model = drizzle_model(frames, &shifts, &alphas, &late, size, 0.70, callbacks)?;
    let (q_sharp, nrmse) = compact_quality(frames, &shifts, &alphas, &model, callbacks)?;
    let sharp_z = robust_z(&q_sharp, included);
    let lap_z = robust_z(&data.lap_norm, included);
    let error_z = robust_z(&nrmse, included);
    let mut scores: Vec<_> = (0..data.len())
        .map(|k| 0.6 * sharp_z[k] + 0.4 * lap_z[k] - 0.35 * error_z[k])
        .collect();
    if data.mode == TargetMode::Transit && included.len() >= 3 {
        let detail = transit_detail(frames, &shifts, &model, &mut fft, callbacks)?;
        if included.iter().filter(|&&k| detail[k] != 0.0).count() >= 3 {
            let detail_z = robust_z(&detail, included);
            scores = (0..data.len())
                .map(|k| 0.8 * detail_z[k] - 0.2 * error_z[k])
                .collect();
        }
    }
    let mut offsets = [[0.0; 2]; 3];
    if frames.channels == 3 {
        let slice = s![size / 2 - 56..size / 2 + 56, size / 2 - 56..size / 2 + 56];
        let green = model.index_axis(Axis(2), 1);
        for c in [0, 2] {
            callbacks.check()?;
            let plane = model.index_axis(Axis(2), c);
            offsets[c] = fft_shift(green.slice(slice), plane.slice(slice), 50, &mut fft)
                .map(|d| d.clamp(-4.0, 4.0));
        }
    }
    callbacks.report(98, "配准与质量分析完成")?;
    Ok(AlignmentResult {
        shifts_xy: shifts,
        alphas,
        q_sharp,
        nrmse,
        quality_score: scores,
        rgb_offsets_2x: offsets,
        reference_model: model,
        lunar_ap: None,
        rgb_scales: [1.0; 3],
    })
}

fn fft2(data: &mut [Complex64], h: usize, w: usize, planner: &mut FftPlanner<f64>, inverse: bool) {
    let row_fft = planner.plan_fft(
        w,
        if inverse {
            rustfft::FftDirection::Inverse
        } else {
            rustfft::FftDirection::Forward
        },
    );
    let mut scratch = vec![Complex64::default(); row_fft.get_inplace_scratch_len()];
    for row in data.chunks_exact_mut(w) {
        row_fft.process_with_scratch(row, &mut scratch);
    }
    let column_fft = planner.plan_fft(h, row_fft.fft_direction());
    scratch.resize(column_fft.get_inplace_scratch_len(), Complex64::default());
    let mut column = vec![Complex64::default(); h];
    for x in 0..w {
        for y in 0..h {
            column[y] = data[y * w + x];
        }
        column_fft.process_with_scratch(&mut column, &mut scratch);
        for y in 0..h {
            data[y * w + x] = column[y];
        }
    }
}

fn frequency(index: usize, len: usize) -> f64 {
    if index < len.div_ceil(2) {
        index as f64 / len as f64
    } else {
        index as f64 / len as f64 - 1.0
    }
}

fn spectrum(image: ArrayView2<'_, f64>, fft: &mut FftPlanner<f64>) -> Vec<Complex64> {
    let mut values: Vec<_> = image.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fft2(&mut values, image.nrows(), image.ncols(), fft, false);
    values
}

fn spectral_filter(
    spectrum: &[Complex64],
    dims: (usize, usize),
    sigma: f64,
    outer: Option<f64>,
    fft: &mut FftPlanner<f64>,
) -> Array2<f64> {
    let (h, w) = dims;
    let decay = |i: usize, len: usize| -0.5 * (TAU * frequency(i, len)).powi(2);
    let ys: Vec<_> = (0..h).map(|y| decay(y, h)).collect();
    let xs: Vec<_> = (0..w).map(|x| decay(x, w)).collect();
    let mut filtered: Vec<_> = spectrum
        .iter()
        .enumerate()
        .map(|(i, sample)| {
            let d = ys[i / w] + xs[i % w];
            let gain = (sigma * sigma * d).exp() - outer.map_or(0.0, |s| (s * s * d).exp());
            sample * gain
        })
        .collect();
    fft2(&mut filtered, h, w, fft, true);
    Array2::from_shape_fn(dims, |(y, x)| filtered[y * w + x].re / (h * w) as f64)
}

fn fft_shift(
    reference: ArrayView2<'_, f64>,
    moving: ArrayView2<'_, f64>,
    upsample: usize,
    fft: &mut FftPlanner<f64>,
) -> [f64; 2] {
    let (h, w) = reference.dim();
    let wy = hanning(h);
    let wx = hanning(w);
    let prepare = |image: ArrayView2<'_, f64>| {
        let mean = image.mean().unwrap_or(0.0);
        Array2::from_shape_fn((h, w), |(y, x)| (image[(y, x)] - mean) * (wy[y] * wx[x]))
    };
    let r = spectrum(prepare(reference).view(), fft);
    let m = spectrum(prepare(moving).view(), fft);
    let cross: Vec<_> = r.into_iter().zip(m).map(|(r, m)| r * m.conj()).collect();
    if cross.iter().all(|v| v.norm_sqr() == 0.0) {
        return [0.0; 2];
    }
    let mut surface = cross.clone();
    fft2(&mut surface, h, w, fft, true);
    let peak =
        surface.iter().enumerate().fold(
            0,
            |peak, (i, value)| {
                if value.re > surface[peak].re { i } else { peak }
            },
        );
    let wrap = |i: usize, len: usize| {
        if i > len / 2 {
            i as f64 - len as f64
        } else {
            i as f64
        }
    };
    let base_y = wrap(peak / w, h);
    let base_x = wrap(peak % w, w);
    // Evaluate the inverse DFT around the integer peak on the same grid as Python.
    let grid = |base: f64| {
        (0..=2 * upsample)
            .map(|i| base + (i as f64 / upsample as f64 - 1.0))
            .collect::<Vec<_>>()
    };
    let xs = grid(base_x);
    let ys = grid(base_y);
    let x_basis: Vec<Vec<_>> = xs
        .iter()
        .map(|&pos| {
            (0..w)
                .map(|j| Complex64::from_polar(1.0, TAU * pos * frequency(j, w)))
                .collect()
        })
        .collect();
    let mut row_transform = vec![Complex64::default(); w];
    let mut maximum = f64::NEG_INFINITY;
    let mut shift = [0.0; 2];
    for sy in ys {
        row_transform.fill(Complex64::default());
        for (j, row) in cross.chunks_exact(w).enumerate() {
            let weight = Complex64::from_polar(1.0, TAU * sy * frequency(j, h));
            for (output, &value) in row_transform.iter_mut().zip(row) {
                *output += weight * value;
            }
        }
        for (&sx, basis) in xs.iter().zip(&x_basis) {
            let score = row_transform
                .iter()
                .zip(basis)
                .map(|(a, b)| (a * b).re)
                .sum::<f64>();
            if score > maximum {
                maximum = score;
                shift = [-sx, -sy];
            }
        }
    }
    if w == 1 {
        shift[0] = 0.0;
    }
    if h == 1 {
        shift[1] = 0.0;
    }
    shift
}

fn seed_transit(
    frames: &Frames<'_>,
    indices: &[usize],
    shifts: &mut [[f64; 2]],
    fft: &mut FftPlanner<f64>,
    callbacks: Callbacks<'_>,
) -> CoreResult<()> {
    if indices.len() < 2 {
        return Ok(());
    }
    let edge = indices.len() / 4;
    let ref_idx = best_frame(&indices[edge..indices.len() - edge], &frames.data.lap_norm);
    let silhouette = |k, center| -> CoreResult<_> {
        let signal = frames.signal(k)?;
        let floor = (0.015 * frames.data.raw_max)
            .max(0.06 * signal.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let signal = signal.mapv(|v| f64::from(((v as f32 - floor as f32).max(0.0)).sqrt()));
        Ok(centered(signal.view(), frames.relative(k, center)))
    };
    let reference = silhouette(ref_idx, shifts[ref_idx])?;
    if reference.iter().all(|v| *v == 0.0) {
        return Ok(());
    }
    let limit = frames.height.min(frames.width) as f64 / 3.0;
    for &k in indices.iter().filter(|&&k| k != ref_idx) {
        callbacks.check()?;
        let moving = silhouette(k, shifts[k])?;
        let [dx, dy] = fft_shift(reference.view(), moving.view(), 12, fft);
        if dx.hypot(dy) <= limit {
            shifts[k][0] += dx;
            shifts[k][1] += dy;
        }
    }
    Ok(())
}

fn transit_feature(
    frames: &Frames<'_>,
    k: usize,
    shift: [f64; 2],
    band: [f64; 2],
    fft: &mut FftPlanner<f64>,
) -> CoreResult<(Array2<f64>, f64)> {
    let signal = frames.signal(k)?.mapv(|v| {
        let normalized = (v as f32 / frames.data.raw_max as f32 - 0.015).max(0.0);
        f64::from((8.0 * normalized).ln_1p())
    });
    let signal = centered(signal.view(), frames.relative(k, shift));
    let mut detail = spectral_filter(
        &spectrum(signal.view(), fft),
        signal.dim(),
        band[0],
        Some(band[1]),
        fft,
    );
    let norm = l2(detail.view());
    detail /= norm.max(1e-12);
    Ok((detail, norm))
}

fn l2(data: ArrayView2<'_, f64>) -> f64 {
    data.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn coherence(
    frames: &Frames<'_>,
    indices: &[usize],
    shifts: &[[f64; 2]],
    fft: &mut FftPlanner<f64>,
    callbacks: Callbacks<'_>,
) -> CoreResult<f64> {
    let mut total = Array2::zeros((frames.height, frames.width));
    let mut count = 0;
    for &k in indices {
        callbacks.check()?;
        let (detail, norm) = transit_feature(frames, k, shifts[k], [1.0, 7.0], fft)?;
        if norm > 1e-12 {
            total += &detail;
            count += 1;
        }
    }
    Ok(l2(total.view()) / f64::from(count.max(1)))
}

fn refine_transit(
    frames: &Frames<'_>,
    indices: &[usize],
    shifts: &mut [[f64; 2]],
    fft: &mut FftPlanner<f64>,
    callbacks: Callbacks<'_>,
) -> CoreResult<()> {
    let mut reference = Array2::<f64>::zeros((frames.height, frames.width));
    for k in members(indices, 16) {
        callbacks.check()?;
        reference += &transit_feature(frames, k, shifts[k], [1.3, 9.0], fft)?.0;
    }
    let norm = l2(reference.view());
    if norm < 1e-12 {
        return Ok(());
    }
    reference /= norm;
    let mut corrections = Vec::new();
    for &k in indices {
        callbacks.check()?;
        let (moving, _) = transit_feature(frames, k, shifts[k], [1.3, 9.0], fft)?;
        let dot = reference
            .iter()
            .zip(&moving)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        if dot >= 0.65 {
            let [dx, dy] = fft_shift(reference.view(), moving.view(), 48, fft);
            if dx.hypot(dy) <= 2.0 {
                corrections.push((k, dx, dy));
            }
        }
    }
    if corrections.len() >= 3 {
        let mx = median(&corrections.iter().map(|c| c.1).collect::<Vec<_>>());
        let my = median(&corrections.iter().map(|c| c.2).collect::<Vec<_>>());
        let mut candidate = shifts.to_vec();
        for (k, dx, dy) in corrections {
            candidate[k][0] += dx - mx;
            candidate[k][1] += dy - my;
        }
        let old = coherence(frames, indices, shifts, fft, callbacks)?;
        let new = coherence(frames, indices, &candidate, fft, callbacks)?;
        if (1.0 - new * new) / (1.0 - old * old).max(1e-9) <= 0.85 && new - old >= 0.004 {
            shifts.copy_from_slice(&candidate);
        }
    }
    Ok(())
}

fn transit_detail(
    frames: &Frames<'_>,
    shifts: &[[f64; 2]],
    model: &Array3<f64>,
    fft: &mut FftPlanner<f64>,
    callbacks: Callbacks<'_>,
) -> CoreResult<Vec<f64>> {
    let dims = (frames.height, frames.width);
    let plane = model.index_axis(Axis(2), usize::from(frames.channels == 3));
    let reference = Array2::from_shape_fn(dims, |(y, x)| {
        sample(
            plane,
            2.0 * y as f64 - dims.0 as f64 + plane.nrows() as f64 * 0.5,
            2.0 * x as f64 - dims.1 as f64 + plane.ncols() as f64 * 0.5,
        )
    });
    let smooth = spectral_filter(&spectrum(reference.view(), fft), dims, 2.0, None, fft);
    let peak = smooth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cutoff = (0.12 * peak).max(0.004 * frames.data.raw_max);
    let foreground: Vec<_> = smooth
        .indexed_iter()
        .filter(|&(_, &v)| v > cutoff)
        .map(|(p, _)| p)
        .collect();
    let sky: Vec<_> = smooth
        .indexed_iter()
        .filter(|&((y, x), &v)| {
            v < 0.02 * peak && y >= 8 && x >= 8 && y + 8 < dims.0 && x + 8 < dims.1
        })
        .map(|(p, _)| p)
        .collect();
    let minimum = ((0.65 * foreground.len() as f64) as usize).max(16);
    let mut scores = vec![0.0; shifts.len()];
    for (k, &shift) in shifts.iter().enumerate() {
        callbacks.check()?;
        let center = frames.relative(k, shift);
        let inside = frames.mask(k)?.map(|mask| {
            let bad: Vec<_> = mask.iter().map(|&m| m == 0).collect();
            let horizontal = dilate_mask(&bad, dims.0, dims.1, 3);
            let plane = Array2::from_shape_fn(dims, |(y, x)| {
                let contaminated = (y.saturating_sub(3)..=(y + 3).min(dims.0 - 1))
                    .any(|row| horizontal[row * dims.1 + x]);
                f64::from(!contaminated)
            });
            centered(plane.view(), center)
        });
        let usable = |p| inside.as_ref().is_none_or(|mask| mask[p] > 0.99);
        let count = foreground.iter().filter(|&&p| usable(p)).count();
        if count < minimum {
            continue;
        }
        let src = frames.signal(k)?;
        let spec = spectrum(centered(src.view(), center).view(), fft);
        let fine = spectral_filter(&spec, dims, 0.75, Some(1.5), fft);
        let broad = spectral_filter(&spec, dims, 3.0, Some(6.0), fft);
        let noise_values: Vec<_> = sky
            .iter()
            .copied()
            .filter(|&p| usable(p))
            .map(|p| fine[p])
            .collect();
        let noise = if noise_values.len() >= 32 {
            mad(&noise_values) / 0.67449
        } else {
            0.0
        };
        let energy = |plane: &Array2<f64>| {
            foreground
                .iter()
                .copied()
                .filter(|&p| usable(p))
                .map(|p| plane[p].powi(2))
                .sum::<f64>()
                / count as f64
        };
        scores[k] = ((energy(&fine) - noise * noise).max(0.0) / energy(&broad).max(1e-12)).sqrt();
    }
    Ok(scores)
}

fn mad(values: &[f64]) -> f64 {
    let middle = median(values);
    median(
        &values
            .iter()
            .map(|v| (v - middle).abs())
            .collect::<Vec<_>>(),
    )
}

fn bin(raw: ArrayView2<'_, f32>, factor: usize) -> Array2<f64> {
    Array2::from_shape_fn((raw.nrows() / factor, raw.ncols() / factor), |(y, x)| {
        let mut sum = 0.0_f32;
        for row in y * factor..(y + 1) * factor {
            for col in x * factor..(x + 1) * factor {
                sum += raw[(row, col)];
            }
        }
        f64::from(sum / (factor * factor) as f32)
    })
}

fn overlap_axis(length: usize, shift: isize) -> (Range<usize>, Range<usize>) {
    let length = length as isize;
    if shift.unsigned_abs() >= length as usize {
        return (0..0, 0..0);
    }
    let start = 0.max(-shift);
    let end = length.min(length - shift);
    (
        start as usize..end as usize,
        (start + shift) as usize..(end + shift) as usize,
    )
}

fn lunar_global(
    frames: &Frames<'_>,
    included: &[usize],
    k_ref: usize,
    callbacks: Callbacks<'_>,
) -> CoreResult<(Vec<[f64; 2]>, Vec<f64>)> {
    let data = frames.data;
    let factor = if frames.height.max(frames.width) <= 2048 {
        2
    } else {
        4
    };
    let scale = factor as f64;
    let ref_bin = bin(frames.raw(k_ref)?, factor);
    let initial_ref = frames.relative(k_ref, data.centroids[k_ref]);
    let mut shifts = data.centroids.clone();
    let mut alphas = vec![1.0; data.len()];
    for (j, &k) in included.iter().enumerate() {
        callbacks.check()?;
        let initial = frames.relative(k, data.centroids[k]);
        let mut dx = initial[0] - initial_ref[0];
        let mut dy = initial[1] - initial_ref[1];
        if k != k_ref {
            let ix = (dx / scale).round_ties_even() as isize;
            let iy = (dy / scale).round_ties_even() as isize;
            let (rx, mx) = overlap_axis(ref_bin.ncols(), ix);
            let (ry, my) = overlap_axis(ref_bin.nrows(), iy);
            if rx.len() >= 24 && ry.len() >= 24 {
                let moving = bin(frames.raw(k)?, factor);
                let r = ref_bin.slice(s![ry, rx]);
                let m = moving.slice(s![my, mx]);
                let (ux, uy) = phase_correlation_2d(r, m)?;
                dx = (ix as f64 + ux) * scale;
                dy = (iy as f64 + uy) * scale;
                alphas[k] =
                    (m.mean().unwrap_or(0.0) / r.mean().unwrap_or(0.0).max(1e-6)).clamp(0.35, 2.5);
            }
        }
        let origin = data.origins[k];
        shifts[k] = [
            f64::from(origin[0]) + frames.width as f64 * 0.5 + dx,
            f64::from(origin[1]) + frames.height as f64 * 0.5 + dy,
        ];
        stage_progress(
            callbacks,
            j,
            included.len(),
            8..26,
            "月面配准：锁定全局漂移",
        )?;
    }
    normalize_alphas(&mut alphas, included);
    Ok((shifts, alphas))
}

fn stage_progress(
    callbacks: Callbacks<'_>,
    j: usize,
    count: usize,
    percent: Range<u8>,
    message: &str,
) -> CoreResult<()> {
    if (j + 1).is_multiple_of((count / 10).max(1)) || j + 1 == count {
        let progress =
            percent.start + (usize::from(percent.end - percent.start) * (j + 1) / count) as u8;
        callbacks.report(progress, &format!("{message} {}/{count}", j + 1))?;
    }
    Ok(())
}

fn patch_size(requested: usize, shorter: usize) -> usize {
    let nominal = if requested > 0 {
        requested
    } else {
        match shorter {
            0..=640 => 64,
            641..=1200 => 96,
            1201..=2000 => 128,
            2001..=3000 => 192,
            _ => 256,
        }
    };
    (nominal / 2 * 2)
        .min(shorter.saturating_sub(8) / 2 * 2)
        .max(32)
        .min(shorter / 2 * 2)
}

fn ap_axis(side: usize, len: usize) -> Vec<usize> {
    let half = side / 2;
    let step = (side / 4 * 2).max(16);
    let last = len - half;
    let mut centers: Vec<_> = (half..=last).step_by(step).collect();
    if centers.last().copied() != Some(last) {
        centers.push(last);
    }
    centers
}

fn binomial(image: ArrayView2<'_, f64>) -> Array2<f64> {
    let (h, w) = image.dim();
    let tap = [1.0_f32, 4.0, 6.0, 4.0, 1.0];
    let coord = |p: usize, i: usize, len: usize| (p + i).saturating_sub(2).min(len - 1);
    let horizontal = Array2::from_shape_fn((h, w), |(y, x)| {
        tap.iter()
            .enumerate()
            .map(|(i, &a)| a * image[(y, coord(x, i, w))] as f32)
            .sum::<f32>()
            / 16.0
    });
    Array2::from_shape_fn((h, w), |(y, x)| {
        f64::from(
            tap.iter()
                .enumerate()
                .map(|(i, &a)| a * horizontal[(coord(y, i, h), x)])
                .sum::<f32>()
                / 16.0,
        )
    })
}

fn border_connected(image: ArrayView2<'_, f64>, limit: f64) -> Array2<bool> {
    let (h, w) = image.dim();
    let mut result = Array2::from_elem((h, w), false);
    let mut queue = VecDeque::new();
    let mut add = |y, x| {
        if !result[(y, x)] && image[(y, x)] <= limit {
            result[(y, x)] = true;
            queue.push_back((y, x));
        }
    };
    for x in 0..w {
        add(0, x);
        add(h - 1, x);
    }
    for y in 0..h {
        add(y, 0);
        add(y, w - 1);
    }
    while let Some((y, x)) = queue.pop_front() {
        for p in [
            (y.saturating_sub(1), x),
            ((y + 1).min(h - 1), x),
            (y, x.saturating_sub(1)),
            (y, (x + 1).min(w - 1)),
        ] {
            if !result[p] && image[p] <= limit {
                result[p] = true;
                queue.push_back(p);
            }
        }
    }
    result
}

fn ap_grid(reference: &Array2<f64>, side: usize, frame_count: usize, k_ref: usize) -> LunarAPData {
    let (h, w) = reference.dim();
    let half = side / 2;
    let xs = ap_axis(side, w);
    let ys = ap_axis(side, h);
    let smooth = binomial(binomial(reference.view()).view());
    let [gx, gy] = gradients(smooth.view());
    let mut noise = Vec::new();
    let coarse = reference.slice(s![..;2, ..;2]);
    if coarse.nrows() >= 4 && coarse.ncols() >= 4 {
        for y in 1..coarse.nrows() - 1 {
            for x in 1..coarse.ncols() - 1 {
                noise.push(
                    (4.0 * coarse[(y, x)]
                        - coarse[(y - 1, x)]
                        - coarse[(y + 1, x)]
                        - coarse[(y, x - 1)]
                        - coarse[(y, x + 1)])
                        .abs(),
                );
            }
        }
    }
    let noise = if noise.is_empty() {
        0.0
    } else {
        0.14 * 1.4826 * median(&noise) / 20.0_f64.sqrt()
    };
    let stride = (h.max(w) / 512).max(1);
    let surface = Array2::from_shape_fn((h.div_ceil(stride), w.div_ceil(stride)), |(y, x)| {
        reference[(y * stride, x * stride)]
    });
    let mut edge = Vec::new();
    edge.extend(surface.row(0));
    edge.extend(surface.row(surface.nrows() - 1));
    edge.extend(surface.column(0));
    edge.extend(surface.column(surface.ncols() - 1));
    let sky_level = median(&edge);
    let sky_sigma = 1.4826 * mad(&edge);
    let contrast = percentile(&surface.iter().copied().collect::<Vec<_>>(), 0.98) - sky_level;
    let upper = sky_level + (5.0 * sky_sigma).max(0.025 * contrast);
    let sky_regions =
        (contrast > (12.0 * sky_sigma).max(1e-9)).then(|| border_connected(surface.view(), upper));
    let mut centers = Vec::new();
    let mut sky = Vec::new();
    let mut scores = Vec::new();
    for y in ys {
        for &x in &xs {
            centers.push([x as f64, y as f64]);
            let sky_center = sky_regions
                .as_ref()
                .is_some_and(|mask| mask[(y / stride, x / stride)]);
            sky.push(
                sky_center
                    && reference
                        .slice(s![y - half..y + half, x - half..x + half])
                        .iter()
                        .all(|&v| v <= upper),
            );
            let sum = if side > 4 {
                let rois = s![y - half + 2..y + half - 2, x - half + 2..x + half - 2];
                gx.slice(rois)
                    .iter()
                    .zip(gy.slice(rois))
                    .map(|(x, y)| x * x + y * y)
                    .sum::<f64>()
                    / ((side - 4) * (side - 4)) as f64
            } else {
                0.0
            };
            scores.push(sum.sqrt());
        }
    }
    let mut positive: Vec<_> = scores.iter().copied().filter(|&v| v > 0.0).collect();
    positive.sort_unstable_by(|a, b| b.total_cmp(a));
    let count = centers.len().div_ceil(50).max(3).min(positive.len());
    let top = positive[..count].iter().sum::<f64>() / count.max(1) as f64;
    let threshold = (0.06 * top).max(3.0 * noise).max(1e-9);
    let mut has_texture: Vec<_> = scores
        .iter()
        .zip(&sky)
        .map(|(&v, &sky)| v >= threshold && !sky)
        .collect();
    if !has_texture.iter().any(|&v| v) {
        let candidates: Vec<_> = (0..scores.len())
            .filter(|&i| !sky[i] && scores[i] > 0.0)
            .collect();
        if !candidates.is_empty() {
            has_texture[best_frame(&candidates, &scores)] = true;
        }
    }
    let shape = (centers.len(), frame_count);
    LunarAPData {
        ap_centers: centers,
        ap_size: side,
        ap_shifts: Array3::zeros((shape.0, shape.1, 2)),
        ap_quality: Array2::zeros(shape),
        ap_valid: Array2::from_elem(shape, false),
        ref_frame_idx: k_ref,
        has_texture,
        is_sky: Some(sky),
    }
}

fn ap_position(center: [f64; 2], drift: [f64; 2]) -> [f64; 2] {
    [center[0] + drift[0], center[1] + drift[1]]
}

fn ap_inside([x, y]: [f64; 2], half: f64, dims: (usize, usize), margin: f64) -> bool {
    x >= half + margin
        && x <= dims.1 as f64 - half - margin
        && y >= half + margin
        && y <= dims.0 as f64 - half - margin
}

fn quality_tables(frames: &Frames<'_>, raw: ArrayView2<'_, f32>) -> [Array2<f64>; 2] {
    let color = frames.channels == 3;
    let (h, w) = raw.dim();
    let (h, w) = if color { (h / 2, w / 2) } else { (h, w) };
    let sites = bayer_channel_slices(frames.data.bayer_pattern);
    let cell = |(y, x), r, c| raw[(2 * r + y, 2 * c + x)];
    let mut energy = Array2::<f64>::zeros((h + 1, w + 1));
    let mut signal = energy.clone();
    for y in 0..h {
        for x in 0..w {
            let (e, s) = if color {
                let a = |y, x| cell(sites.green1, y, x);
                let b = |y, x| cell(sites.green2, y, x);
                let s = a(y, x) + b(y, x);
                let e = if h > 1 && w > 1 {
                    let (y, x) = (y.min(h - 2), x.min(w - 2));
                    let horiz = if sites.green1 == (0, 1) {
                        a(y, x) - b(y, x + 1)
                    } else {
                        a(y, x + 1) - b(y, x)
                    };
                    horiz.powi(2) + (a(y + 1, x) - b(y, x)).powi(2) + (a(y, x) - b(y, x)).powi(2)
                } else {
                    0.0
                };
                (e, s)
            } else {
                let e = if y > 0 && x > 0 && y + 1 < h && x + 1 < w {
                    (raw[(y, x + 1)] - raw[(y, x - 1)]).powi(2)
                        + (raw[(y + 1, x)] - raw[(y - 1, x)]).powi(2)
                } else {
                    0.0
                };
                (e, raw[(y, x)].max(0.0))
            };
            energy[(y + 1, x + 1)] = energy[(y, x + 1)] + f64::from(e);
            signal[(y + 1, x + 1)] = signal[(y, x + 1)] + f64::from(s);
        }
    }
    // Match the vertical-then-horizontal summed-area tables used for AP quality.
    for y in 1..=h {
        for x in 1..=w {
            energy[(y, x)] += energy[(y, x - 1)];
            signal[(y, x)] += signal[(y, x - 1)];
        }
    }
    [energy, signal]
}

fn ap_quality(
    frames: &Frames<'_>,
    included: &[usize],
    drift: &[[f64; 2]],
    ap: &mut LunarAPData,
    callbacks: Callbacks<'_>,
) -> CoreResult<()> {
    let half = ap.ap_size as f64 * 0.5;
    let divisor = if frames.channels == 3 { 2 } else { 1 };
    let side = (ap.ap_size / divisor) as isize;
    for (j, &k) in included.iter().enumerate() {
        callbacks.check()?;
        let [energy, signal] = quality_tables(frames, frames.raw(k)?);
        let (h, w) = energy.dim();
        let range = |pos: f64, len: usize| {
            let lo = ((pos - half).round_ties_even() as isize).div_euclid(divisor as isize);
            let clamp = |v: isize| v.clamp(0, len as isize - 1) as usize;
            (clamp(lo), clamp(lo + side))
        };
        for (m, &center) in ap.ap_centers.iter().enumerate() {
            let [x, y] = ap_position(center, drift[k]);
            if x <= -half
                || y <= -half
                || x >= frames.width as f64 + half
                || y >= frames.height as f64 + half
            {
                continue;
            }
            ap.ap_valid[(m, k)] = true;
            let (x0, x1) = range(x, w);
            let (y0, y1) = range(y, h);
            let sum = |p: &Array2<f64>| p[(y1, x1)] - p[(y0, x1)] - p[(y1, x0)] + p[(y0, x0)];
            let area = ((y1 - y0) * (x1 - x0)) as f64 / (side * side) as f64;
            ap.ap_quality[(m, k)] = (sum(&energy).max(0.0) * area).sqrt()
                / sum(&signal).max(1e-6 * frames.data.raw_max)
                * 1e3;
        }
        stage_progress(
            callbacks,
            j,
            included.len(),
            36..50,
            "月面配准：评估各 AP 锐度",
        )?;
    }
    Ok(())
}

struct ApTemplate {
    samples: Vec<(usize, usize, f64, [f64; 3], f64)>,
    normal: [[f64; 3]; 3],
    pad: usize,
}

impl ApTemplate {
    fn new(image: ArrayView2<'_, f64>, [gx, gy]: [ArrayView2<'_, f64>; 2], pad: usize) -> Self {
        let side = image.nrows();
        let window = hanning(side - 2 * pad);
        let mut fit = LeastSquares::default();
        let mut samples = Vec::with_capacity(window.len() * window.len());
        for y in pad..side - pad {
            for x in pad..side - pad {
                let weight = window[y - pad] * window[x - pad];
                let jac = [-gx[(y, x)], -gy[(y, x)], 1.0];
                fit.add(jac, 0.0, weight);
                samples.push((x, y, image[(y, x)], jac, weight));
            }
        }
        for i in 0..3 {
            fit.normal[i][i] += 1e-6;
            for j in 0..i {
                fit.normal[i][j] = fit.normal[j][i];
            }
        }
        Self {
            samples,
            normal: fit.normal,
            pad,
        }
    }

    fn sampled(
        &self,
        image: ArrayView2<'_, f64>,
        x: usize,
        y: usize,
        offset: [f64; 2],
        fit: [f64; 3],
    ) -> f64 {
        let low = -(self.pad as f64) + 0.001;
        let high = self.pad as f64 - 1.001;
        sample(
            image,
            y as f64 + (offset[1] + fit[1]).clamp(low, high),
            x as f64 + (offset[0] + fit[0]).clamp(low, high),
        )
    }

    fn refine(
        &self,
        image: ArrayView2<'_, f64>,
        offset: [f64; 2],
        mut fit: [f64; 3],
        coarse: bool,
    ) -> [f64; 3] {
        let (iterations, step, limit, epsilon) = if coarse {
            (3, 0.8, 2.0, 0.005)
        } else {
            (4, 0.9, 4.0, 0.002)
        };
        for _ in 0..iterations {
            let mut rhs = [0.0; 3];
            for &(x, y, target, jac, weight) in &self.samples {
                let residual = self.sampled(image, x, y, offset, fit) - target - fit[2];
                for i in 0..3 {
                    rhs[i] += jac[i] * weight * residual;
                }
            }
            let [dx, dy, db] = solve3(self.normal, rhs);
            let (dx, dy) = (dx.clamp(-step, step), dy.clamp(-step, step));
            fit[0] = (fit[0] + dx).clamp(-limit, limit);
            fit[1] = (fit[1] + dy).clamp(-limit, limit);
            fit[2] += db;
            if dx.abs().max(dy.abs()) < epsilon {
                break;
            }
        }
        fit
    }

    fn correlation(&self, image: ArrayView2<'_, f64>, offset: [f64; 2], fit: [f64; 3]) -> f64 {
        let mut stat = [0.0; 6];
        for &(x, y, target, _, w) in &self.samples {
            let v = self.sampled(image, x, y, offset, fit);
            for (sum, n) in stat.iter_mut().zip([
                w,
                w * v,
                w * target,
                w * v * v,
                w * target * target,
                w * v * target,
            ]) {
                *sum += n;
            }
        }
        let [weight, sx, sy, xx, yy, xy] = stat;
        let weight = weight.max(1e-9);
        (xy - sx * sy / weight)
            / ((xx - sx * sx / weight).max(1e-12) * (yy - sy * sy / weight).max(1e-12)).sqrt()
    }
}

fn lunar_local(
    frames: &Frames<'_>,
    reference: &Array2<f64>,
    included: &[usize],
    alphas: &[f64],
    drift: &[[f64; 2]],
    ap: &mut LunarAPData,
    callbacks: Callbacks<'_>,
) -> CoreResult<()> {
    let side = ap.ap_size;
    let half = side as f64 * 0.5;
    let dims = reference.dim();
    let [gx, gy] = gradients(reference.view());
    let textured: Vec<_> = (0..ap.ap_centers.len())
        .filter(|&m| ap.has_texture[m])
        .collect();
    for (j, &m) in textured.iter().enumerate() {
        callbacks.check()?;
        let center = ap.ap_centers[m];
        let can_fit: Vec<_> = included
            .iter()
            .copied()
            .filter(|&k| ap_inside(ap_position(center, drift[k]), half, dims, 4.0))
            .collect();
        if can_fit.len() >= 2 && side >= 8 {
            let (x, y) = ((center[0] - half) as usize, (center[1] - half) as usize);
            let roi = s![y..y + side, x..x + side];
            let target = reference.slice(roi);
            let template = ApTemplate::new(
                target,
                [gx.slice(roi), gy.slice(roi)],
                ((side - 4) / 2).min(7),
            );
            let margin = if side / 2 >= 16 { 4 } else { 3 };
            let coarse = (side / 2 >= 2 * margin + 6).then(|| {
                let base = bin(target.mapv(|v| v as f32).view(), 2);
                let gradient = gradients(base.view());
                ApTemplate::new(base.view(), gradient.each_ref().map(|v| v.view()), margin)
            });
            let mut accepted = Vec::new();
            for &k in &can_fit {
                callbacks.check()?;
                let [x, y] = ap_position(center, drift[k]).map(|v| v - half);
                let px = even_window_start(x + half, side, dims.1);
                let py = even_window_start(y + half, side, dims.0);
                let offset = [x - px as f64, y - py as f64];
                let raw = frames.raw(k)?;
                let obs = green(frames, raw.slice(s![py..py + side, px..px + side]));
                let inv = (1.0 / alphas[k].max(1e-3)) as f32;
                let normalized = obs.mapv(|v| v * inv);
                let mut fit = [0.0; 3];
                if let Some(coarse) = &coarse {
                    let obs = bin(normalized.view(), 2);
                    fit = coarse.refine(obs.view(), offset.map(|v| v * 0.5), fit, true);
                    fit[0] *= 2.0;
                    fit[1] *= 2.0;
                }
                let obs = normalized.mapv(f64::from);
                fit = template.refine(obs.view(), offset, fit, false);
                if fit[0].hypot(fit[1]) <= 3.9
                    && template.correlation(obs.view(), offset, fit) >= 0.50
                {
                    accepted.push((k, [fit[0], fit[1]]));
                }
            }
            if !accepted.is_empty() {
                for c in 0..2 {
                    let mean =
                        accepted.iter().map(|(_, xy)| xy[c]).sum::<f64>() / accepted.len() as f64;
                    for &k in &can_fit {
                        ap.ap_shifts[(m, k, c)] = -mean;
                    }
                    for &(k, xy) in &accepted {
                        ap.ap_shifts[(m, k, c)] += xy[c];
                    }
                }
            }
        }
        stage_progress(callbacks, j, textured.len(), 52..90, "月面 AP 局部对齐")?;
    }
    for (m, &[x, y]) in ap.ap_centers.iter().enumerate() {
        if ap.has_texture[m] || textured.is_empty() {
            continue;
        }
        callbacks.check()?;
        let mut nearest: Vec<_> = textured
            .iter()
            .map(|&i| {
                let [px, py] = ap.ap_centers[i];
                ((x - px).powi(2) + (y - py).powi(2), i)
            })
            .collect();
        nearest.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        nearest.truncate(4);
        let total: f64 = nearest.iter().map(|&(d, _)| 1.0 / (d + half * half)).sum();
        for &k in included {
            for c in 0..2 {
                ap.ap_shifts[(m, k, c)] = nearest
                    .iter()
                    .map(|&(d, i)| ap.ap_shifts[(i, k, c)] / (d + half * half))
                    .sum::<f64>()
                    / total;
            }
        }
    }
    Ok(())
}

fn lunar(
    frames: &Frames<'_>,
    included: &[usize],
    hint: usize,
    callbacks: Callbacks<'_>,
) -> CoreResult<AlignmentResult> {
    let data = frames.data;
    let edge = included.len() / 5;
    let k_ref = best_frame(&included[edge..included.len() - edge], &data.lap_norm);
    callbacks.report(8, &format!("月面配准：选定第 {} 帧作为参考", k_ref + 1))?;
    let (shifts, alphas) = lunar_global(frames, included, k_ref, callbacks)?;
    let drift: Vec<_> = shifts
        .iter()
        .enumerate()
        .map(|(k, &shift)| {
            let [x, y] = frames.relative(k, shift);
            [
                x - frames.width as f64 * 0.5,
                y - frames.height as f64 * 0.5,
            ]
        })
        .collect();
    callbacks.report(28, "准备月面参考图和 AP 控制点")?;
    let reference =
        green(frames, frames.raw(k_ref)?).mapv(|v| f64::from(v / alphas[k_ref].max(1e-3) as f32));
    let side = patch_size(hint, frames.height.min(frames.width));
    let mut ap = ap_grid(&reference, side, data.len(), k_ref);
    callbacks.report(
        36,
        &format!("评估 {} 个 AP 的局部锐度", ap.ap_centers.len()),
    )?;
    ap_quality(frames, included, &drift, &mut ap, callbacks)?;
    callbacks.report(52, "拟合 AP 局部位移")?;
    lunar_local(
        frames, &reference, included, &alphas, &drift, &mut ap, callbacks,
    )?;
    let mut sharp = vec![0.0; data.len()];
    let mut nrmse = vec![0.0; data.len()];
    let mut ap_z = Array2::<f64>::zeros(ap.ap_quality.dim());
    for m in 0..ap.ap_centers.len() {
        callbacks.check()?;
        let visible: Vec<_> = included
            .iter()
            .copied()
            .filter(|&k| ap.ap_valid[(m, k)])
            .collect();
        if visible.len() >= 3 {
            let values: Vec<_> = visible.iter().map(|&k| ap.ap_quality[(m, k)]).collect();
            let (center, scale) = robust_params(&values);
            for (k, value) in visible.into_iter().zip(values) {
                ap_z[(m, k)] = (value - center) / scale;
            }
        }
    }
    let mut scores: Vec<_> = robust_z(&data.lap_norm, included)
        .into_iter()
        .map(|v| 0.35 * v)
        .collect();
    for &k in included {
        callbacks.check()?;
        let visible: Vec<_> = (0..ap.ap_centers.len())
            .filter(|&m| ap.ap_valid[(m, k)])
            .collect();
        if !visible.is_empty() {
            let count = visible.len() as f64;
            sharp[k] = visible.iter().map(|&m| ap.ap_quality[(m, k)]).sum::<f64>() / count;
            scores[k] += 0.65 * visible.iter().map(|&m| ap_z[(m, k)]).sum::<f64>() / count;
            nrmse[k] = median(
                &visible
                    .iter()
                    .map(|&m| ap.ap_shifts[(m, k, 0)].hypot(ap.ap_shifts[(m, k, 1)]))
                    .collect::<Vec<_>>(),
            );
        }
    }
    let (offsets, scales) = if frames.channels == 3 {
        callbacks.report(93, "用多帧 CFA 切片估计 RGB 位移与倍率")?;
        chromatic(frames, included, callbacks)?
    } else {
        ([[0.0; 2]; 3], [1.0; 3])
    };
    let model = Array3::from_shape_fn(
        (frames.height, frames.width, frames.channels),
        |(y, x, _)| reference[(y, x)],
    );
    callbacks.report(98, "月面多点 AP 配准完成")?;
    Ok(AlignmentResult {
        shifts_xy: shifts,
        alphas,
        q_sharp: sharp,
        nrmse,
        quality_score: scores,
        rgb_offsets_2x: offsets,
        reference_model: model,
        lunar_ap: Some(ap),
        rgb_scales: scales,
    })
}

type ChromaticGeometry = ([[f64; 2]; 3], [f64; 3]);

fn normalized(values: &[f64]) -> Option<(Vec<f64>, f64)> {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sigma =
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt();
    (sigma > 1e-12).then(|| (values.iter().map(|v| (v - mean) / sigma).collect(), sigma))
}

fn chromatic_patch(
    reference: ArrayView2<'_, f64>,
    moving: ArrayView2<'_, f64>,
    mut shift: [f64; 2],
) -> Option<[f64; 2]> {
    const MARGIN: usize = 7;
    let (h, w) = reference.dim();
    let target: Vec<_> = reference
        .slice(s![MARGIN..h - MARGIN, MARGIN..w - MARGIN])
        .iter()
        .copied()
        .collect();
    let (target, _) = normalized(&target)?;
    let count = target.len() as f64;
    let mut values = vec![0.0; target.len()];
    let mut gradients = vec![[0.0; 2]; target.len()];
    for _ in 0..16 {
        let [dx, dy] = shift;
        if dx.abs().max(dy.abs()) > (MARGIN - 2) as f64 {
            return None;
        }
        let (ix, iy) = (dx.floor() as isize, dy.floor() as isize);
        let (fx, fy) = (dx - ix as f64, dy - iy as f64);
        let mut i = 0;
        let mut g_mean = [0.0; 2];
        for row in MARGIN..h - MARGIN {
            for col in MARGIN..w - MARGIN {
                let y = row.checked_add_signed(iy)?;
                let x = col.checked_add_signed(ix)?;
                let [a, b, c, d] = [
                    moving[(y, x)],
                    moving[(y, x + 1)],
                    moving[(y + 1, x)],
                    moving[(y + 1, x + 1)],
                ];
                values[i] = (1.0 - fy) * ((1.0 - fx) * a + fx * b) + fy * ((1.0 - fx) * c + fx * d);
                let gx = (1.0 - fy) * (b - a) + fy * (d - c);
                let gy = (1.0 - fx) * (c - a) + fx * (d - b);
                gradients[i] = [gx, gy];
                g_mean[0] += gx;
                g_mean[1] += gy;
                i += 1;
            }
        }
        g_mean = g_mean.map(|v| v / count);
        let (values, sigma) = normalized(&values)?;
        let projections: [f64; 2] = std::array::from_fn(|c| {
            values
                .iter()
                .zip(&gradients)
                .map(|(&v, g)| v * g[c])
                .sum::<f64>()
                / count
        });
        let (mut xx, mut xy, mut yy, mut rx, mut ry, mut corr) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for ((&t, v), g) in target.iter().zip(values).zip(&gradients) {
            let gx = (g[0] - g_mean[0] - v * projections[0]) / sigma;
            let gy = (g[1] - g_mean[1] - v * projections[1]) / sigma;
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
            rx += gx * (t - v);
            ry += gy * (t - v);
            corr += t * v;
        }
        let det = xx * yy - xy * xy;
        if det <= 1e-8 * count * count {
            return None;
        }
        let dx = (yy * rx - xy * ry) / det;
        let dy = (xx * ry - xy * rx) / det;
        if dx.hypot(dy) < 0.004 {
            return (corr / count >= 0.94).then_some(shift);
        }
        shift[0] += dx.clamp(-1.5, 1.5);
        shift[1] += dy.clamp(-1.5, 1.5);
    }
    None
}

fn channel_shift(
    planes: &[Array2<f64>],
    sites: &[(usize, usize); 4],
    channel: usize,
) -> Option<[f64; 2]> {
    let mut estimates = [[0.0; 2]; 2];
    for (i, green) in [1, 2].into_iter().enumerate() {
        let delta = [
            sites[channel].1 as f64 - sites[green].1 as f64,
            sites[channel].0 as f64 - sites[green].0 as f64,
        ];
        let shift = chromatic_patch(
            planes[green].view(),
            planes[channel].view(),
            delta.map(|v| -0.5 * v),
        )?;
        estimates[i] = [2.0 * shift[0] + delta[0], 2.0 * shift[1] + delta[1]];
    }
    let [[x0, y0], [x1, y1]] = estimates;
    ((x1 - x0).hypot(y1 - y0) <= 0.18).then_some([(x0 + x1) * 0.5, (y0 + y1) * 0.5])
}

type ColorSample = [f64; 4]; // Sensor-relative x, y followed by native dx, dy.

fn median_sample(samples: &[ColorSample]) -> ColorSample {
    std::array::from_fn(|c| median(&samples.iter().map(|row| row[c]).collect::<Vec<_>>()))
}

fn fit_magnification(mut regions: Vec<ColorSample>) -> ([f64; 2], f64) {
    let [_, _, tx, ty] = median_sample(&regions);
    let translation = ([tx, ty], 1.0);
    for pass in 0..2 {
        if regions.len() < 6
            || (0..2).any(|c| {
                let hi = regions
                    .iter()
                    .map(|r| r[c])
                    .fold(f64::NEG_INFINITY, f64::max);
                let lo = regions.iter().map(|r| r[c]).fold(f64::INFINITY, f64::min);
                hi - lo < 32.0
            })
        {
            return translation;
        }
        let mean: [f64; 4] = std::array::from_fn(|c| {
            regions.iter().map(|r| r[c]).sum::<f64>() / regions.len() as f64
        });
        let energy: [f64; 2] =
            std::array::from_fn(|c| regions.iter().map(|r| (r[c] - mean[c]).powi(2)).sum());
        let products: [f64; 2] = std::array::from_fn(|c| {
            regions
                .iter()
                .map(|r| (r[c] - mean[c]) * (r[c + 2] - mean[c + 2]))
                .sum()
        });
        let e = energy[0] + energy[1];
        let slope = (products[0] + products[1]) / e;
        let residual: Vec<_> = regions
            .iter()
            .map(|r| {
                (r[2] - mean[2] - slope * (r[0] - mean[0]))
                    .hypot(r[3] - mean[3] - slope * (r[1] - mean[1]))
            })
            .collect();
        if pass == 0 {
            let threshold = median(&residual) + (4.0 * mad(&residual)).max(0.025);
            regions = regions
                .into_iter()
                .zip(residual)
                .filter_map(|(row, error)| (error <= threshold).then_some(row))
                .collect();
        } else {
            let noise = (residual.iter().map(|v| v * v).sum::<f64>()
                / (2 * regions.len() - 3) as f64)
                .sqrt()
                .max(0.0075);
            let uncertainty = 3.0 * noise * (1.0 / energy[0] + 1.0 / energy[1]).sqrt();
            if slope.abs() > 3.0 * noise / e.sqrt()
                && slope.abs() <= 0.01
                && (products[1] / energy[1] - products[0] / energy[0]).abs() <= uncertainty
            {
                return (
                    [mean[2] - slope * mean[0], mean[3] - slope * mean[1]],
                    1.0 + slope,
                );
            }
        }
    }
    translation
}

fn chromatic(
    frames: &Frames<'_>,
    indices: &[usize],
    callbacks: Callbacks<'_>,
) -> CoreResult<ChromaticGeometry> {
    let mut offsets = [[0.0; 2]; 3];
    let mut scales = [1.0; 3];
    let (h, w) = (frames.height / 2, frames.width / 2);
    let side = h.min(w).min(64);
    if side < 24 {
        return Ok((offsets, scales));
    }
    let starts = |length: usize| {
        let count = (1 + ((length - side) as f64 / (side as f64 * 0.7)).ceil() as usize).min(9);
        (0..count)
            .map(|i| {
                (i as f64 * (length - side) as f64 / (count - 1).max(1) as f64).round_ties_even()
                    as usize
            })
            .collect::<Vec<_>>()
    };
    let xs = starts(w);
    let ys = starts(h);
    let mut samples = [
        vec![Vec::<ColorSample>::new(); xs.len() * ys.len()],
        vec![Vec::new(); xs.len() * ys.len()],
    ];
    let layout = bayer_channel_slices(frames.data.bayer_pattern);
    let sites = [layout.red, layout.green1, layout.green2, layout.blue];
    let pad = 8;
    let padded = side + 2 * pad;
    let mirror = |v: usize| {
        let v = v.abs_diff(pad) as isize;
        let max = side as isize - 1;
        (if v > max { 2 * max - v } else { v }) as usize
    };
    let mut fft = FftPlanner::new();
    for k in members(indices, 11) {
        callbacks.check()?;
        let raw = frames.raw(k)?;
        let peak = percentile(
            &raw.slice(s![..;16, ..;16])
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
            0.95,
        );
        let threshold = (0.008 * peak).max(1e-7 * frames.data.raw_max);
        let [ox, oy] = frames.data.origins[k];
        for (i, &y) in ys.iter().enumerate() {
            for (j, &x) in xs.iter().enumerate() {
                callbacks.check()?;
                let mut planes = Vec::with_capacity(4);
                for (dy, dx) in sites {
                    let plane = Array2::from_shape_fn((padded, padded), |(row, col)| {
                        f64::from(raw[(2 * (y + mirror(row)) + dy, 2 * (x + mirror(col)) + dx)])
                    });
                    let filtered = spectral_filter(
                        &spectrum(plane.view(), &mut fft),
                        plane.dim(),
                        1.35,
                        Some(5.5),
                        &mut fft,
                    );
                    planes.push(
                        filtered
                            .slice(s![pad..pad + side, pad..pad + side])
                            .to_owned(),
                    );
                }
                let greens: Vec<_> = planes[1].iter().chain(&planes[2]).copied().collect();
                if normalized(&greens).is_none_or(|(_, sigma)| sigma < threshold) {
                    continue;
                }
                let px = (2 * x + side) as f64 - 0.5 + f64::from(ox)
                    - 0.5 * frames.data.sensor_width as f64;
                let py = (2 * y + side) as f64 - 0.5 + f64::from(oy)
                    - 0.5 * frames.data.sensor_height as f64;
                for (list, channel) in samples.iter_mut().zip([0, 3]) {
                    if let Some([dx, dy]) = channel_shift(&planes, &sites, channel) {
                        list[i * xs.len() + j].push([px, py, dx, dy]);
                    }
                }
            }
        }
    }
    for (list, channel) in samples.iter().zip([0, 2]) {
        let regions: Vec<_> = list
            .iter()
            .filter(|v| !v.is_empty())
            .map(|v| median_sample(v))
            .collect();
        if !regions.is_empty() {
            let (shift, scale) = fit_magnification(regions);
            offsets[channel] = shift.map(|d| 2.0 * d);
            scales[channel] = scale;
        }
    }
    Ok((offsets, scales))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{BayerPattern, Tensor3};

    fn fixture(
        crops: Tensor3<f32>,
        mode: TargetMode,
        bayer: Option<BayerPattern>,
        raw_max: f64,
    ) -> CoreResult<ExtractedDataset> {
        let [n, h, w] = crops.shape();
        let mut fluxes = Vec::with_capacity(n);
        for k in 0..n {
            fluxes.push(crops.frame(k)?.iter().map(|&v| f64::from(v)).sum());
        }
        Ok(ExtractedDataset {
            source_path: "synthetic".into(),
            mode,
            is_color: bayer.is_some(),
            bayer_pattern: bayer.unwrap_or(BayerPattern::Rggb),
            crop_size: h.max(w),
            raw_max,
            frame_names: (0..n).map(|k| k.to_string()).collect(),
            crops: MonoStack::F32(crops),
            rgb_crops: None,
            origins: vec![[0, 0]; n],
            centroids: vec![[w as f64 * 0.5, h as f64 * 0.5]; n],
            timestamps_sec: vec![0.0; n],
            fluxes,
            peaks: vec![0.0; n],
            sharp_raw: vec![1.0; n],
            sharp_norm: vec![1.0; n],
            lap_norm: vec![1.0; n],
            included: vec![true; n],
            exclude_reasons: vec![String::new(); n],
            bg_vals: vec![vec![0.0; if bayer.is_some() { 4 } else { 1 }]; n],
            static_masks: None,
            static_centers: vec![],
            sensor_width: w,
            sensor_height: h,
            crop_h: h,
            crop_w: w,
            rgb_bg_vals: None,
        })
    }

    #[test]
    fn compact_bayer_tracks_the_planet_with_an_off_axis_moon() -> CoreResult<()> {
        let motion = [
            [-1.4, 0.3],
            [0.7, -1.4],
            [1.1, 1.3],
            [-0.65, -0.4],
            [0.0, 0.52],
            [0.42, -0.16],
            [-1.34, -1.43],
            [1.32, -0.02],
            [0.32, 1.22],
            [-0.33, 0.18],
        ];
        let pattern = BayerPattern::Rggb;
        let mut crops = Tensor3::zeros(motion.len(), 128, 128)?;
        for (k, [dx, dy]) in motion.into_iter().enumerate() {
            for ((y, x), v) in crops.frame_mut(k)?.indexed_iter_mut() {
                let px = x as f64 - 64.0 - dx;
                let py = y as f64 - 64.0 - dy;
                let disc = 0.36
                    * (1.0 - (((px / 12.0).hypot(py / 11.0) - 1.0) * 6.0).tanh())
                    * (1.0 + 0.16 * (0.55 * py).cos());
                let ring = 0.52 * (-(((px / 1.35).hypot(py / 0.5) - 17.0) / 1.8).powi(2)).exp();
                let moon = 0.28
                    * (-((px - 44.0 + 0.25 * k as f64).powi(2) + (py + 36.0).powi(2)) / 5.0).exp();
                let gain = [0.95, 1.0, 0.8][pattern.channel_at(y, x) as usize];
                *v = ((disc + ring + moon) * gain * 65500.0) as f32;
            }
        }
        let mut dataset = fixture(crops, TargetMode::Planet, Some(pattern), 65535.0)?;
        for (center, [dx, dy]) in dataset.centroids.iter_mut().zip(motion) {
            center[0] += dx;
            center[1] += dy;
        }
        dataset.included[9] = false;
        let alignment = align_and_score(&dataset, 0, None, None)?;
        let second = align_and_score(&dataset, 0, None, None)?;
        assert_eq!(alignment, second);
        assert_eq!(alignment.shifts_xy[9], dataset.centroids[9]);
        assert_eq!(alignment.reference_model.dim().2, 3);
        let mut errors: Vec<_> = alignment
            .shifts_xy
            .iter()
            .zip(motion)
            .take(9)
            .map(|(a, m)| [a[0] - m[0], a[1] - m[1]])
            .collect();
        let center: [f64; 2] =
            std::array::from_fn(|c| median(&errors.iter().map(|e| e[c]).collect::<Vec<_>>()));
        errors.iter_mut().for_each(|e| {
            e[0] -= center[0];
            e[1] -= center[1];
        });
        let rms = (errors
            .iter()
            .map(|e| e[0] * e[0] + e[1] * e[1])
            .sum::<f64>()
            / errors.len() as f64)
            .sqrt();
        assert!(rms < 0.06, "{rms} {errors:?}");
        Ok(())
    }

    #[test]
    fn transit_recovers_large_extraction_center_errors() -> CoreResult<()> {
        let motion = [[-17.4, 13.5], [0.0, 0.0], [25.6, -11.1], [8.7, 15.2]];
        let seed_error = [[21.0, -19.0], [-13.0, 14.0], [-24.0, 14.0], [11.0, -18.0]];
        let mut crops = Tensor3::zeros(motion.len(), 192, 192)?;
        for (k, [dx, dy]) in motion.into_iter().enumerate() {
            for ((y, x), value) in crops.frame_mut(k)?.indexed_iter_mut() {
                let (x, y) = (x as f64 - 96.0 - dx, y as f64 - 96.0 - dy);
                let body = 0.72 * (-(x / 5.0).powi(2) - (y / 32.0).powi(2)).exp();
                let top = 0.42 * (-((x - 6.0) / 22.0).powi(2) - ((y + 33.0) / 5.0).powi(2)).exp();
                let middle =
                    0.54 * (-((x + 13.0) / 17.0).powi(2) - ((y - 5.0) / 6.0).powi(2)).exp();
                let bottom =
                    0.38 * (-((x - 13.0) / 15.0).powi(2) - ((y - 27.0) / 4.0).powi(2)).exp();
                *value = (body + top + middle + bottom) as f32;
            }
        }
        let mut data = fixture(crops, TargetMode::Transit, None, 1.0)?;
        for ((center, motion), error) in data.centroids.iter_mut().zip(motion).zip(seed_error) {
            for c in 0..2 {
                center[c] += motion[c] + error[c];
            }
        }
        let result = align_and_score(&data, 0, None, None)?;
        for (actual, expected) in result.shifts_xy.iter().zip(motion) {
            for c in 0..2 {
                let error = actual[c] - result.shifts_xy[1][c] - expected[c];
                assert!(error.abs() < 0.5, "{error} {:?}", result.shifts_xy);
            }
        }
        Ok(())
    }

    #[test]
    fn lunar_sky_is_pedestal_invariant_and_partial_aps_remain_valid() -> CoreResult<()> {
        let mut sky = Vec::new();
        for pedestal in [0.0, 0.44] {
            let mut crops = Tensor3::zeros(4, 96, 128)?;
            for (k, dx) in [0.0_f64, 4.0, 8.0, 120.0].into_iter().enumerate() {
                for ((y, x), value) in crops.frame_mut(k)?.indexed_iter_mut() {
                    let radius = (x as f64 - 64.0 - dx).hypot(y as f64 - 48.0);
                    *value = (pedestal + if radius < 28.0 { 0.36 } else { 0.01 }) as f32;
                }
            }
            let mut data = fixture(crops, TargetMode::Lunar, None, 1.0)?;
            for (center, dx) in data.centroids.iter_mut().zip([0.0, 4.0, 8.0, 120.0]) {
                center[0] += dx;
            }
            let alignment = align_and_score(&data, 32, None, None)?;
            let ap = alignment
                .lunar_ap
                .ok_or_else(|| CoreError::invalid_data("missing APs"))?;
            assert_eq!(ap.ap_size, 32);
            assert_eq!(ap.ref_frame_idx, 0);
            assert!(ap.ap_valid.column(3).iter().any(|v| *v));
            assert!(ap.ap_valid.column(3).iter().any(|v| !*v));
            assert!((alignment.shifts_xy[2][0] - 72.0).abs() < 0.2);
            sky.push(ap.is_sky);
        }
        assert!(sky[0].as_ref().is_some_and(|sky| sky.iter().any(|&v| v)));
        assert_eq!(sky[0], sky[1]);
        Ok(())
    }

    #[test]
    fn lunar_chromatic_fit_recovers_offset_and_optional_magnification() -> CoreResult<()> {
        const SIZE: (usize, usize) = (256, 320);
        let pattern = BayerPattern::Grbg;
        let scales = [1.0034, 1.0, 1.0];
        let offsets = [[0.54, -0.26], [0.0, 0.0], [-0.38, 0.32]];
        let origins = [[30, 24], [44, 30], [38, 28], [40, 26]];
        let mut crops = Tensor3::zeros(origins.len(), SIZE.0, SIZE.1)?;
        let waves = [
            [0.13, 0.21],
            [-0.21, 0.056],
            [-0.008, 0.28],
            [0.255, 0.028],
            [-0.155, -0.165],
            [0.03, -0.076],
            [0.193, 0.11],
            [0.232, -0.18],
            [-0.029, -0.218],
            [-0.075, 0.097],
            [0.085, -0.15],
            [-0.09, -0.019],
            [0.281, -0.012],
            [-0.039, 0.29],
        ];
        for (k, [ox, oy]) in origins.into_iter().enumerate() {
            for ((y, x), v) in crops.frame_mut(k)?.indexed_iter_mut() {
                let c = pattern.channel_at(y, x) as usize;
                let xx = (x as f64 + f64::from(ox) - 262.0 - offsets[c][0]) / scales[c];
                let yy = (y as f64 + f64::from(oy) - 204.0 - offsets[c][1]) / scales[c];
                let detail = waves
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (p[0] * xx + p[1] * yy + 2.4 * i as f64).sin())
                    .sum::<f64>();
                *v = ((0.44 + 0.023 * detail) * [1.11, 1.0, 0.81][c]) as f32;
            }
        }
        let mut data = fixture(crops, TargetMode::Lunar, Some(pattern), 1.0)?;
        data.origins = origins.to_vec();
        for (center, origin) in data.centroids.iter_mut().zip(origins) {
            center[0] += f64::from(origin[0]);
            center[1] += f64::from(origin[1]);
        }
        data.sensor_width = 524;
        data.sensor_height = 408;
        let result = align_and_score(&data, 0, None, None)?;
        for c in [0, 2] {
            assert!(
                (result.rgb_scales[c] - scales[c]).abs() <= 0.0001,
                "{:?}",
                result.rgb_scales
            );
            assert!(
                (result.rgb_offsets_2x[c][0] - 2.0 * offsets[c][0]).abs() <= 0.04,
                "{:?}",
                result.rgb_offsets_2x
            );
            assert!(
                (result.rgb_offsets_2x[c][1] - 2.0 * offsets[c][1]).abs() <= 0.04,
                "{:?}",
                result.rgb_offsets_2x
            );
        }
        Ok(())
    }

    #[test]
    fn validates_inclusion_and_honors_progress_and_cancellation() -> CoreResult<()> {
        let crops = Tensor3::zeros(1, 24, 32)?;
        let mut data = fixture(crops, TargetMode::Planet, None, 1.0)?;
        let progress = Arc::new(Mutex::new(Vec::new()));
        let reporter = Arc::clone(&progress);
        align_and_score(
            &data,
            0,
            Some(&move |pct, _| reporter.lock().unwrap().push(pct)),
            None,
        )?;
        let progress = progress.lock().unwrap();
        assert_eq!(progress.last(), Some(&98));
        assert!(progress.windows(2).all(|p| p[0] <= p[1]));
        let cancel = Arc::new(AtomicBool::new(false));
        let canceller = Arc::clone(&cancel);
        let result = align_and_score(
            &data,
            0,
            Some(&move |_, _| canceller.store(true, Ordering::Relaxed)),
            Some(&move || cancel.load(Ordering::Relaxed)),
        );
        assert!(matches!(result, Err(CoreError::Interrupted)));
        data.included[0] = false;
        assert!(matches!(
            align_and_score(&data, 0, None, None),
            Err(CoreError::InvalidData(_))
        ));
        Ok(())
    }
}
