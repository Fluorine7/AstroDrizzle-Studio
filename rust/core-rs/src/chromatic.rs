use std::f64::consts::PI;
use std::sync::Arc;

use ndarray::Array2;
use rustfft::num_complex::Complex;

use crate::extractor::{CancelFlag, ProgressCallback};
use crate::numeric::{fft2_forward, fft2_inverse_normalized, median, percentile};
use crate::{BayerPattern, CoreError, CoreResult, ExtractedDataset, bayer_channel_slices};

pub type ChromaticOffsets = [[f64; 2]; 3];
pub type ChromaticScales = [f64; 3];

fn patch_shift(
    reference: Array2<f64>,
    moving: &Array2<f64>,
    initial_xy: [f64; 2],
) -> Option<[f64; 2]> {
    let margin = 7_usize;
    let (height, width) = reference.dim();
    if height <= 2 * margin || width <= 2 * margin {
        return None;
    }
    let target_original = reference
        .slice(ndarray::s![margin..height - margin, margin..width - margin])
        .to_owned();
    let target_mean = target_original.mean()?;
    let target_sigma = standard_deviation(target_original.iter().copied(), target_mean);
    if target_sigma <= 1e-12 {
        return None;
    }
    let target = target_original.mapv(|value| (value - target_mean) / target_sigma);
    let mut dx = initial_xy[0];
    let mut dy = initial_xy[1];
    for _ in 0..16 {
        if dx.abs().max(dy.abs()) > (margin - 2) as f64 {
            return None;
        }
        let ix = dx.floor() as isize;
        let iy = dy.floor() as isize;
        let fx = dx - ix as f64;
        let fy = dy - iy as f64;
        let x0 = margin as isize + ix;
        let y0 = margin as isize + iy;
        let sample_height = height - 2 * margin;
        let sample_width = width - 2 * margin;
        let mut samples = Array2::<f64>::zeros((sample_height, sample_width));
        let mut gx_values = Array2::<f64>::zeros((sample_height, sample_width));
        let mut gy_values = Array2::<f64>::zeros((sample_height, sample_width));
        for y in 0..sample_height {
            for x in 0..sample_width {
                let xx = x0 + x as isize;
                let yy = y0 + y as isize;
                let a = moving[(yy as usize, xx as usize)];
                let b = moving[(yy as usize, xx as usize + 1)];
                let c = moving[(yy as usize + 1, xx as usize)];
                let d = moving[(yy as usize + 1, xx as usize + 1)];
                samples[(y, x)] =
                    (1.0 - fy) * ((1.0 - fx) * a + fx * b) + fy * ((1.0 - fx) * c + fx * d);
                gx_values[(y, x)] = (1.0 - fy) * (b - a) + fy * (d - c);
                gy_values[(y, x)] = (1.0 - fx) * (c - a) + fx * (d - b);
            }
        }
        let sample_mean = samples.mean()?;
        let sigma = standard_deviation(samples.iter().copied(), sample_mean);
        if sigma <= 1e-12 {
            return None;
        }
        let normalized = samples.mapv(|value| (value - sample_mean) / sigma);
        for (normalized, gradient) in normalized.iter().zip(gx_values.iter()) {
            let _ = (normalized, gradient);
        }
        let normalized_mean = normalized.mean()?;
        let _ = normalized_mean;
        let gx_mean = gx_values.mean()?;
        let gy_mean = gy_values.mean()?;
        let gx_normalized_dot = gx_values
            .iter()
            .zip(normalized.iter())
            .map(|(gradient, value)| gradient * value)
            .sum::<f64>()
            / normalized.len() as f64;
        let gy_normalized_dot = gy_values
            .iter()
            .zip(normalized.iter())
            .map(|(gradient, value)| gradient * value)
            .sum::<f64>()
            / normalized.len() as f64;
        let gx =
            gx_values.mapv(|value| (value - gx_mean - normalized_mean * gx_normalized_dot) / sigma);
        let gy =
            gy_values.mapv(|value| (value - gy_mean - normalized_mean * gy_normalized_dot) / sigma);
        let gxgy = gx.iter().zip(gy.iter()).map(|(a, b)| a * b).sum::<f64>() / gx.len() as f64;
        let normal_xx = gx.iter().map(|value| value * value).sum::<f64>() / gx.len() as f64;
        let normal_yy = gy.iter().map(|value| value * value).sum::<f64>() / gy.len() as f64;
        let determinant = normal_xx * normal_yy - gxgy * gxgy;
        if determinant <= 1e-8 {
            return None;
        }
        let residual = &target - &normalized;
        let rhs_x = gx
            .iter()
            .zip(residual.iter())
            .map(|(gradient, residual)| gradient * residual)
            .sum::<f64>()
            / gx.len() as f64;
        let rhs_y = gy
            .iter()
            .zip(residual.iter())
            .map(|(gradient, residual)| gradient * residual)
            .sum::<f64>()
            / gy.len() as f64;
        let step_x = (normal_yy * rhs_x - gxgy * rhs_y) / determinant;
        let step_y = (normal_xx * rhs_y - gxgy * rhs_x) / determinant;
        if step_x.hypot(step_y) < 0.004 {
            let correlation = target
                .iter()
                .zip(normalized.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / target.len() as f64;
            return (correlation >= 0.94).then_some([dx, dy]);
        }
        dx += step_x.clamp(-1.5, 1.5);
        dy += step_y.clamp(-1.5, 1.5);
    }
    None
}

fn channel_patch_shift(
    planes: &[Array2<f64>],
    sites_xy: &[[f64; 2]; 4],
    channel: usize,
) -> Option<[f64; 2]> {
    let mut estimates = Vec::with_capacity(2);
    for green in [1_usize, 2] {
        let site_delta = [
            sites_xy[channel][0] - sites_xy[green][0],
            sites_xy[channel][1] - sites_xy[green][1],
        ];
        let shift = patch_shift(
            planes[green].clone(),
            &planes[channel],
            [-0.5 * site_delta[0], -0.5 * site_delta[1]],
        )?;
        estimates.push([
            2.0 * shift[0] + site_delta[0],
            2.0 * shift[1] + site_delta[1],
        ]);
    }
    if (estimates[0][0] - estimates[1][0]).hypot(estimates[0][1] - estimates[1][1]) > 0.18 {
        None
    } else {
        Some([
            0.5 * (estimates[0][0] + estimates[1][0]),
            0.5 * (estimates[0][1] + estimates[1][1]),
        ])
    }
}

fn fit_magnification(positions: &[[f64; 2]], displacements: &[[f64; 2]]) -> ([f64; 2], f64) {
    if positions.is_empty() {
        return ([0.0, 0.0], 1.0);
    }
    let x_ptp = positions
        .iter()
        .map(|value| value[0])
        .fold(f64::NEG_INFINITY, f64::max)
        - positions
            .iter()
            .map(|value| value[0])
            .fold(f64::INFINITY, f64::min);
    let y_ptp = positions
        .iter()
        .map(|value| value[1])
        .fold(f64::NEG_INFINITY, f64::max)
        - positions
            .iter()
            .map(|value| value[1])
            .fold(f64::INFINITY, f64::min);
    let median_translation = [
        median(
            &displacements
                .iter()
                .map(|value| value[0])
                .collect::<Vec<_>>(),
        ),
        median(
            &displacements
                .iter()
                .map(|value| value[1])
                .collect::<Vec<_>>(),
        ),
    ];
    if positions.len() < 6 || x_ptp.min(y_ptp) < 32.0 {
        return (median_translation, 1.0);
    }
    let mut positions = positions.to_vec();
    let mut displacements = displacements.to_vec();
    let mut residual = Vec::new();
    let mut mean_shift = [0.0, 0.0];
    let mut slope = 0.0;
    let mut products = [0.0, 0.0];
    let mut energy = [0.0, 0.0];
    for attempt in 0..2 {
        let center = [
            positions.iter().map(|value| value[0]).sum::<f64>() / positions.len() as f64,
            positions.iter().map(|value| value[1]).sum::<f64>() / positions.len() as f64,
        ];
        mean_shift = [
            displacements.iter().map(|value| value[0]).sum::<f64>() / displacements.len() as f64,
            displacements.iter().map(|value| value[1]).sum::<f64>() / displacements.len() as f64,
        ];
        energy = [0.0, 0.0];
        products = [0.0, 0.0];
        for (position, displacement) in positions.iter().zip(&displacements) {
            let xy = [position[0] - center[0], position[1] - center[1]];
            energy[0] += xy[0] * xy[0];
            energy[1] += xy[1] * xy[1];
            products[0] += xy[0] * (displacement[0] - mean_shift[0]);
            products[1] += xy[1] * (displacement[1] - mean_shift[1]);
        }
        slope = (products[0] + products[1]) / (energy[0] + energy[1]);
        residual = positions
            .iter()
            .zip(&displacements)
            .map(|(position, displacement)| {
                [
                    displacement[0] - mean_shift[0] - slope * (position[0] - center[0]),
                    displacement[1] - mean_shift[1] - slope * (position[1] - center[1]),
                ]
            })
            .collect::<Vec<_>>();
        if attempt == 0 {
            let error = residual
                .iter()
                .map(|value| value[0].hypot(value[1]))
                .collect::<Vec<_>>();
            let error_median = median(&error);
            let deviations = error
                .iter()
                .map(|value| (value - error_median).abs())
                .collect::<Vec<_>>();
            let threshold = error_median + 0.025_f64.max(4.0 * median(&deviations));
            let keep = error
                .iter()
                .map(|value| *value <= threshold)
                .collect::<Vec<_>>();
            positions = positions
                .iter()
                .zip(&keep)
                .filter_map(|(value, keep)| keep.then_some(*value))
                .collect();
            displacements = displacements
                .iter()
                .zip(&keep)
                .filter_map(|(value, keep)| keep.then_some(*value))
                .collect();
            if positions.len() < 6 {
                return (median_translation, 1.0);
            }
            let x_ptp = positions
                .iter()
                .map(|value| value[0])
                .fold(f64::NEG_INFINITY, f64::max)
                - positions
                    .iter()
                    .map(|value| value[0])
                    .fold(f64::INFINITY, f64::min);
            let y_ptp = positions
                .iter()
                .map(|value| value[1])
                .fold(f64::NEG_INFINITY, f64::max)
                - positions
                    .iter()
                    .map(|value| value[1])
                    .fold(f64::INFINITY, f64::min);
            if x_ptp.min(y_ptp) < 32.0 {
                return (median_translation, 1.0);
            }
        }
    }
    let residual_sum = residual
        .iter()
        .map(|value| value[0] * value[0] + value[1] * value[1])
        .sum::<f64>();
    let noise =
        0.0075_f64.max((residual_sum / (2 * positions.len()).saturating_sub(3) as f64).sqrt());
    let energy_sum = energy[0] + energy[1];
    let significance = 3.0 * noise / energy_sum.sqrt();
    let products_normalized = [products[0] / energy[0], products[1] / energy[1]];
    let axis_disagreement = (products_normalized[0] - products_normalized[1]).abs();
    let axis_uncertainty = 3.0 * noise * (1.0 / energy[0] + 1.0 / energy[1]).sqrt();
    if !(significance < slope.abs() && slope.abs() <= 0.01) || axis_disagreement > axis_uncertainty
    {
        return (median_translation, 1.0);
    }
    let center = [
        positions.iter().map(|value| value[0]).sum::<f64>() / positions.len() as f64,
        positions.iter().map(|value| value[1]).sum::<f64>() / positions.len() as f64,
    ];
    (
        [
            mean_shift[0] - slope * center[0],
            mean_shift[1] - slope * center[1],
        ],
        1.0 + slope,
    )
}

pub fn estimate_bayer_chromatic_alignment(
    dataset: &ExtractedDataset,
    pattern: BayerPattern,
    progress_cb: Option<Arc<ProgressCallback>>,
    cancel_flag: Option<Arc<CancelFlag>>,
) -> CoreResult<(ChromaticOffsets, ChromaticScales)> {
    let mut offsets = [[0.0, 0.0]; 3];
    let mut scales = [1.0; 3];
    let half_height = dataset.crop_h / 2;
    let half_width = dataset.crop_w / 2;
    let side = 64.min(half_height).min(half_width);
    if side < 24 {
        return Ok((offsets, scales));
    }
    let starts = |length: usize| {
        let count = 9.min(1 + ((length - side) as f64 / (side as f64 * 0.7)).ceil() as usize);
        linspace_rounded(length - side, count)
    };
    let tiles = starts(half_height)
        .into_iter()
        .flat_map(|y| starts(half_width).into_iter().map(move |x| (y, x)))
        .collect::<Vec<_>>();
    let slices = bayer_channel_slices(pattern);
    let sites = [slices.red, slices.green1, slices.green2, slices.blue];
    let sites_xy = [
        [sites[0].1 as f64, sites[0].0 as f64],
        [sites[1].1 as f64, sites[1].0 as f64],
        [sites[2].1 as f64, sites[2].0 as f64],
        [sites[3].1 as f64, sites[3].0 as f64],
    ];
    let pad = 8_usize;
    let padded = side + 2 * pad;
    let band = band_filter(padded);
    let included = dataset
        .included
        .iter()
        .enumerate()
        .filter_map(|(index, included)| included.then_some(index))
        .collect::<Vec<_>>();
    if included.is_empty() {
        return Ok((offsets, scales));
    }
    let sample_count = 11.min(included.len());
    let frames = linspace_rounded(included.len() - 1, sample_count)
        .into_iter()
        .map(|index| included[index])
        .collect::<Vec<_>>();
    let sensor_center = [
        dataset.sensor_width as f64 * 0.5,
        dataset.sensor_height as f64 * 0.5,
    ];
    let mut samples: [Vec<Vec<[f64; 4]>>; 2] =
        [vec![Vec::new(); tiles.len()], vec![Vec::new(); tiles.len()]];
    for frame_index in frames {
        if cancel_flag.as_ref().is_some_and(|cancel| cancel()) {
            return Err(CoreError::Interrupted);
        }
        let frame = dataset.frame_plane_f64(frame_index)?;
        let mut sparse = Vec::new();
        for y in (0..frame.nrows()).step_by(16) {
            for x in (0..frame.ncols()).step_by(16) {
                sparse.push(frame[(y, x)]);
            }
        }
        let peak = percentile(&sparse, 0.95);
        let min_texture = (1e-7 * dataset.raw_max).max(0.008 * peak);
        for (tile, &(y, x)) in tiles.iter().enumerate() {
            let mut planes = [
                Array2::<f64>::zeros((side, side)),
                Array2::<f64>::zeros((side, side)),
                Array2::<f64>::zeros((side, side)),
                Array2::<f64>::zeros((side, side)),
            ];
            for channel in 0..4 {
                let (dy, dx) = sites[channel];
                for yy in 0..side {
                    for xx in 0..side {
                        planes[channel][(yy, xx)] =
                            frame[(2 * y + 2 * yy + dy, 2 * x + 2 * xx + dx)];
                    }
                }
            }
            let texture = bandpass_planes(&planes, padded, &band);
            if standard_deviation(
                texture[1].iter().chain(texture[2].iter()).copied(),
                texture[1]
                    .iter()
                    .chain(texture[2].iter())
                    .copied()
                    .sum::<f64>()
                    / (2 * side * side) as f64,
            ) < min_texture
            {
                continue;
            }
            let center = [
                2.0 * x as f64 + side as f64 - 0.5 + dataset.origins[frame_index][0] as f64
                    - sensor_center[0],
                2.0 * y as f64 + side as f64 - 0.5 + dataset.origins[frame_index][1] as f64
                    - sensor_center[1],
            ];
            for (sample_index, channel) in [0_usize, 3].into_iter().enumerate() {
                if let Some(shift) = channel_patch_shift(&texture, &sites_xy, channel) {
                    samples[sample_index][tile].push([center[0], center[1], shift[0], shift[1]]);
                }
            }
        }
        if let Some(progress) = progress_cb.as_deref() {
            progress(30, "正在估计 Bayer 色差...");
        }
    }
    for (channel, per_tile) in [(0_usize, &samples[0]), (2_usize, &samples[1])] {
        let regions = per_tile
            .iter()
            .filter(|patch| !patch.is_empty())
            .map(|patch| {
                [
                    median(&patch.iter().map(|value| value[0]).collect::<Vec<_>>()),
                    median(&patch.iter().map(|value| value[1]).collect::<Vec<_>>()),
                    median(&patch.iter().map(|value| value[2]).collect::<Vec<_>>()),
                    median(&patch.iter().map(|value| value[3]).collect::<Vec<_>>()),
                ]
            })
            .collect::<Vec<_>>();
        if !regions.is_empty() {
            let (shift, scale) = fit_magnification(
                &regions
                    .iter()
                    .map(|value| [value[0], value[1]])
                    .collect::<Vec<_>>(),
                &regions
                    .iter()
                    .map(|value| [value[2], value[3]])
                    .collect::<Vec<_>>(),
            );
            offsets[channel] = [2.0 * shift[0], 2.0 * shift[1]];
            scales[channel] = scale;
        }
    }
    Ok((offsets, scales))
}

fn linspace_rounded(maximum: usize, count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0];
    }
    (0..count)
        .map(|index| (index as f64 * maximum as f64 / (count - 1) as f64).round() as usize)
        .collect()
}

fn band_filter(size: usize) -> Vec<f64> {
    let mut band = vec![0.0; size * size];
    for y in 0..size {
        let fy = signed_frequency(y, size);
        for x in 0..size {
            let fx = signed_frequency(x, size);
            let frequency_squared = fy * fy + fx * fx;
            band[y * size + x] = (-2.0 * PI.powi(2) * 1.35_f64.powi(2) * frequency_squared).exp()
                - (-2.0 * PI.powi(2) * 5.5_f64.powi(2) * frequency_squared).exp();
        }
    }
    band
}

fn signed_frequency(index: usize, length: usize) -> f64 {
    let value = if index > length / 2 {
        index as f64 - length as f64
    } else {
        index as f64
    };
    value / length as f64
}

fn bandpass_planes(planes: &[Array2<f64>; 4], padded: usize, band: &[f64]) -> [Array2<f64>; 4] {
    let mut output = [
        Array2::zeros((planes[0].nrows(), planes[0].ncols())),
        Array2::zeros((planes[0].nrows(), planes[0].ncols())),
        Array2::zeros((planes[0].nrows(), planes[0].ncols())),
        Array2::zeros((planes[0].nrows(), planes[0].ncols())),
    ];
    let source_size = planes[0].nrows();
    for channel in 0..4 {
        let mut padded_plane = vec![Complex::new(0.0, 0.0); padded * padded];
        for y in 0..padded {
            for x in 0..padded {
                let source_y = reflect_index(y as isize - 8, source_size);
                let source_x = reflect_index(x as isize - 8, source_size);
                padded_plane[y * padded + x] =
                    Complex::new(planes[channel][(source_y, source_x)], 0.0);
            }
        }
        fft2_forward(&mut padded_plane, padded, padded);
        for (value, filter) in padded_plane.iter_mut().zip(band) {
            *value *= filter;
        }
        fft2_inverse_normalized(&mut padded_plane, padded, padded);
        for y in 0..source_size {
            for x in 0..source_size {
                output[channel][(y, x)] = padded_plane[(y + 8) * padded + x + 8].re;
            }
        }
    }
    output
}

fn reflect_index(mut index: isize, length: usize) -> usize {
    if length <= 1 {
        return 0;
    }
    let period = 2 * length as isize - 2;
    index %= period;
    if index < 0 {
        index += period;
    }
    if index >= length as isize {
        (period - 1 - index) as usize
    } else {
        index as usize
    }
}

fn standard_deviation(values: impl Iterator<Item = f64>, mean: f64) -> f64 {
    let (sum, count) = values.fold((0.0, 0_usize), |(sum, count), value| {
        (sum + (value - mean).powi(2), count + 1)
    });
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).sqrt()
    }
}
