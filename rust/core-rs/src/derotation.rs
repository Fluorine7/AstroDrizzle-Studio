use std::f64::consts::PI;
use std::sync::Arc;

use ndarray::Array2;

use crate::drizzle::{DrizzleKernel, DrizzleOptions, run_drizzle};
use crate::extractor::{CancelFlag, ProgressCallback};
use crate::numeric::{bilinear, linspace_indices};
use crate::{AlignmentResult, BayerPattern, CoreError, CoreResult, ExtractedDataset, MonoStack};

pub const MAX_AUTOMATIC_RATE_DEG_PER_MIN: f64 = 15.0;

#[allow(non_snake_case)]
#[derive(Debug, Clone, PartialEq)]
pub struct DerotationEstimate {
    pub rate_deg_per_min: f64,
    pub total_deg: f64,
    pub duration_sec: f64,
    pub correlation: f64,
    pub method: String,
    pub usable: bool,
}

impl DerotationEstimate {
    pub fn unusable(method: impl Into<String>) -> Self {
        Self {
            rate_deg_per_min: 0.0,
            total_deg: 0.0,
            duration_sec: 0.0,
            correlation: 0.0,
            method: method.into(),
            usable: false,
        }
    }
}

/// Theoretical Alt-Az field rotation in degrees per minute.
///
/// `lat_deg` is geographic latitude, `alt_deg` is altitude above the horizon,
/// and `az_deg` is azimuth measured from north through east.
pub fn calc_altaz_rate_deg_per_min(lat_deg: f64, alt_deg: f64, az_deg: f64) -> f64 {
    let mut cos_alt = (alt_deg * PI / 180.0).cos();
    if cos_alt.abs() < 1e-3 {
        cos_alt = if cos_alt >= 0.0 { 1e-3 } else { -1e-3 };
    }
    0.25068 * (lat_deg * PI / 180.0).cos() * (az_deg * PI / 180.0).cos() / cos_alt
}

pub fn estimate_field_rotation(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    is_color: bool,
    _bayer_pattern: BayerPattern,
    progress_cb: Option<Arc<ProgressCallback>>,
    cancel_flag: Option<Arc<CancelFlag>>,
) -> CoreResult<DerotationEstimate> {
    let included = dataset
        .included
        .iter()
        .enumerate()
        .filter_map(|(index, included)| included.then_some(index))
        .collect::<Vec<_>>();
    if included.len() < 16 {
        return Ok(DerotationEstimate {
            rate_deg_per_min: 0.0,
            total_deg: 0.0,
            duration_sec: 0.0,
            correlation: 1.0,
            method: "帧数不足，跳过场旋测算".to_string(),
            usable: false,
        });
    }
    let min_time = included
        .iter()
        .map(|index| dataset.timestamps_sec[*index])
        .fold(f64::INFINITY, f64::min);
    let max_time = included
        .iter()
        .map(|index| dataset.timestamps_sec[*index])
        .fold(f64::NEG_INFINITY, f64::max);
    let duration = max_time - min_time;
    if duration < 2.0 {
        return Ok(DerotationEstimate {
            rate_deg_per_min: 0.0,
            total_deg: 0.0,
            duration_sec: duration,
            correlation: 1.0,
            method: "拍摄时长 < 2s，无需消场旋".to_string(),
            usable: false,
        });
    }
    report(
        progress_cb.as_deref(),
        15,
        "分段重建首/尾子堆栈以测算实际场旋...",
    );
    check_cancel(cancel_flag.as_deref())?;
    let mut time_order = included.clone();
    time_order.sort_by(|left, right| {
        dataset.timestamps_sec[*left].total_cmp(&dataset.timestamps_sec[*right])
    });
    let quarter = (time_order.len() / 4).max(8);
    let mut early = time_order[..quarter].to_vec();
    let mut late = time_order[time_order.len() - quarter..].to_vec();
    let is_lunar = alignment.lunar_ap.is_some();
    let output_size = 256;
    let (early_image, late_image, early_valid, late_valid) = if is_lunar {
        if quarter > 24 {
            early = linspace_indices(quarter, 24)
                .into_iter()
                .map(|index| early[index])
                .collect();
            late = linspace_indices(quarter, 24)
                .into_iter()
                .map(|index| late[index])
                .collect();
        }
        let (early_image, early_valid) = lunar_rotation_stack(
            dataset,
            alignment,
            &early,
            is_color,
            output_size,
            cancel_flag.as_deref(),
        )?;
        let (late_image, late_valid) = lunar_rotation_stack(
            dataset,
            alignment,
            &late,
            is_color,
            output_size,
            cancel_flag.as_deref(),
        )?;
        (early_image, late_image, early_valid, late_valid)
    } else {
        let options = || DrizzleOptions {
            scale: 2.0,
            out_size: output_size,
            out_hw: Some((output_size, output_size)),
            kernel: DrizzleKernel::Gaussian,
            param: 0.45,
            use_flux_norm: true,
            use_quality_weights: false,
            use_rgb_align: is_color,
            derot_rate_deg_per_min: 0.0,
            epoch_offset_deg: 0.0,
            keep_frac: None,
            preserve_transit_detail: false,
            smooth_transit_chroma: false,
            progress_cb: None,
            cancel_flag: cancel_flag.clone(),
        };
        let early_result = run_drizzle(dataset, alignment, &early, &options())?;
        let late_result = run_drizzle(dataset, alignment, &late, &options())?;
        (
            luminance_mean(&early_result),
            luminance_mean(&late_result),
            Array2::from_elem((output_size, output_size), true),
            Array2::from_elem((output_size, output_size), true),
        )
    };
    let early_time = mean_time(&dataset.timestamps_sec, &early);
    let late_time = mean_time(&dataset.timestamps_sec, &late);
    let delta_minutes = (late_time - early_time) / 60.0;
    if delta_minutes <= 0.0 {
        return Ok(DerotationEstimate {
            rate_deg_per_min: 0.0,
            total_deg: 0.0,
            duration_sec: duration,
            correlation: 0.0,
            method: "首尾堆栈时间跨度不足，跳过场旋测算".to_string(),
            usable: false,
        });
    }
    let maximum_angle = 180.0_f64.min(MAX_AUTOMATIC_RATE_DEG_PER_MIN * delta_minutes);
    report(progress_cb.as_deref(), 65, "拟合首尾帧旋转角度...");
    let center = output_size as f64 / 2.0;
    let peak_value = early_image
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(late_image.iter().copied().fold(0.0_f64, f64::max))
        .max(1e-6);
    let mut mask_points = Vec::new();
    for y in 0..output_size {
        for x in 0..output_size {
            let radius = (x as f64 - center).hypot(y as f64 - center);
            let intensity =
                early_image[(y, x)] > 0.004 * peak_value || late_image[(y, x)] > 0.004 * peak_value;
            if radius >= 8.0
                && radius <= output_size as f64 * 0.46
                && intensity
                && early_valid[(y, x)]
            {
                mask_points.push((
                    y as f64 - center,
                    x as f64 - center,
                    early_image[(y, x)].max(0.0).sqrt(),
                ));
            }
        }
    }
    if mask_points.len() < 30 {
        mask_points.clear();
        for y in 0..output_size {
            for x in 0..output_size {
                let radius = (x as f64 - center).hypot(y as f64 - center);
                if radius >= 4.0
                    && (early_image[(y, x)] > 0.01 * peak_value
                        || late_image[(y, x)] > 0.01 * peak_value)
                {
                    mask_points.push((
                        y as f64 - center,
                        x as f64 - center,
                        early_image[(y, x)].max(0.0).sqrt(),
                    ));
                }
            }
        }
    }
    let late_stretched = late_image.mapv(|value| value.max(0.0).sqrt());
    let late_valid_f64 = late_valid.mapv(f64::from);
    let sampled_points = |angle: f64, dx: f64, dy: f64| -> CoreResult<Vec<(f64, f64, f64, f64)>> {
        check_cancel(cancel_flag.as_deref())?;
        let radians = angle.to_radians();
        let (sine, cosine) = radians.sin_cos();
        let mut points = Vec::with_capacity(mask_points.len());
        for (relative_y, relative_x, early) in &mask_points {
            let source_y = center + sine * relative_x + cosine * relative_y + dy;
            let source_x = center + cosine * relative_x - sine * relative_y + dx;
            let sampled = bilinear(late_stretched.view(), source_y, source_x)?;
            if !is_lunar || bilinear(late_valid_f64.view(), source_y, source_x)? > 0.999 {
                points.push((*early, sampled, source_y, source_x));
            }
        }
        Ok(points)
    };
    let angle_score = |angle: f64, dx: f64, dy: f64| -> CoreResult<f64> {
        let points = sampled_points(angle, dx, dy)?;
        let early_values = points.iter().map(|point| point.0).collect::<Vec<_>>();
        let late_values = points.iter().map(|point| point.1).collect::<Vec<_>>();
        if early_values.len() < 30 {
            return Ok(f64::NEG_INFINITY);
        }
        let early_mean = early_values.iter().sum::<f64>() / early_values.len() as f64;
        let late_mean = late_values.iter().sum::<f64>() / late_values.len() as f64;
        let mut numerator = 0.0;
        let mut early_energy = 0.0;
        let mut late_energy = 0.0;
        for (early, late) in early_values.into_iter().zip(late_values) {
            let early = early - early_mean;
            let late = late - late_mean;
            numerator += early * late;
            early_energy += early * early;
            late_energy += late * late;
        }
        let denominator = (early_energy * late_energy).sqrt();
        Ok(if denominator > 1e-12 {
            numerator / denominator
        } else {
            f64::NEG_INFINITY
        })
    };
    let compact_early = mask_points.iter().map(|point| point.2).collect::<Vec<_>>();
    let mut compact_late = Vec::with_capacity(compact_early.len());
    let mut compact_angle_score = |angle: f64| -> CoreResult<f64> {
        check_cancel(cancel_flag.as_deref())?;
        let radians = angle.to_radians();
        let (sine, cosine) = radians.sin_cos();
        compact_late.clear();
        for (relative_y, relative_x, _) in &mask_points {
            let source_y = center + sine * relative_x + cosine * relative_y;
            let source_x = center + cosine * relative_x - sine * relative_y;
            compact_late.push(bilinear(late_stretched.view(), source_y, source_x)?);
        }
        if compact_early.len() < 30 {
            return Ok(f64::NEG_INFINITY);
        }
        let early_mean = compact_early.iter().sum::<f64>() / compact_early.len() as f64;
        let late_mean = compact_late.iter().sum::<f64>() / compact_late.len() as f64;
        let mut numerator = 0.0;
        let mut early_energy = 0.0;
        let mut late_energy = 0.0;
        for (&early, &late) in compact_early.iter().zip(&compact_late) {
            let early = early - early_mean;
            let late = late - late_mean;
            numerator += early * late;
            early_energy += early * early;
            late_energy += late * late;
        }
        let denominator = (early_energy * late_energy).sqrt();
        Ok(if denominator > 1e-12 {
            numerator / denominator
        } else {
            f64::NEG_INFINITY
        })
    };
    let mut score_angle = |angle: f64, dx: f64, dy: f64| {
        if is_lunar {
            angle_score(angle, dx, dy)
        } else {
            compact_angle_score(angle)
        }
    };
    let mut best_angle = 0.0;
    let mut best_correlation = f64::NEG_INFINITY;
    let mut search_angle = 5.0_f64.min(maximum_angle);
    loop {
        let step = if search_angle <= 5.0 { 0.05 } else { 0.2 };
        let intervals = 20_usize.max((2.0 * search_angle / step).ceil() as usize);
        for index in 0..=intervals {
            let angle = -search_angle + 2.0 * search_angle * index as f64 / intervals as f64;
            let correlation = score_angle(angle, 0.0, 0.0)?;
            if correlation > best_correlation {
                best_correlation = correlation;
                best_angle = angle;
            }
        }
        if search_angle >= maximum_angle
            || search_angle - best_angle.abs() > 2.0 * search_angle / intervals as f64
        {
            break;
        }
        search_angle = (2.0 * search_angle).min(maximum_angle);
    }
    if !best_correlation.is_finite() {
        return Ok(DerotationEstimate {
            rate_deg_per_min: 0.0,
            total_deg: 0.0,
            duration_sec: duration,
            correlation: 0.0,
            method: "首尾堆栈的共同纹理不足，跳过场旋测算".to_string(),
            usable: false,
        });
    }
    for index in 0..=50 {
        let angle = (best_angle - 0.25).max(-maximum_angle)
            + ((best_angle + 0.25).min(maximum_angle) - (best_angle - 0.25).max(-maximum_angle))
                * index as f64
                / 50.0;
        let correlation = score_angle(angle, 0.0, 0.0)?;
        if correlation > best_correlation {
            best_correlation = correlation;
            best_angle = angle;
        }
    }
    if is_lunar {
        let mut gradient_x = Array2::<f64>::zeros(late_stretched.dim());
        let mut gradient_y = Array2::<f64>::zeros(late_stretched.dim());
        let (height, width) = late_stretched.dim();
        for y in 0..height {
            for x in 0..width {
                gradient_x[(y, x)] = if width == 1 {
                    0.0
                } else if x == 0 {
                    late_stretched[(y, 1)] - late_stretched[(y, 0)]
                } else if x + 1 == width {
                    late_stretched[(y, width - 1)] - late_stretched[(y, width - 2)]
                } else {
                    0.5 * (late_stretched[(y, x + 1)] - late_stretched[(y, x - 1)])
                };
                gradient_y[(y, x)] = if height == 1 {
                    0.0
                } else if y == 0 {
                    late_stretched[(1, x)] - late_stretched[(0, x)]
                } else if y + 1 == height {
                    late_stretched[(height - 1, x)] - late_stretched[(height - 2, x)]
                } else {
                    0.5 * (late_stretched[(y + 1, x)] - late_stretched[(y - 1, x)])
                };
            }
        }
        let mut translation_x = 0.0;
        let mut translation_y = 0.0;
        for _ in 0..10 {
            let points = sampled_points(best_angle, translation_x, translation_y)?;
            if points.len() < 30 {
                break;
            }
            let early = points.iter().map(|point| point.0).collect::<Vec<_>>();
            let late = points.iter().map(|point| point.1).collect::<Vec<_>>();
            let early_mean = early.iter().sum::<f64>() / early.len() as f64;
            let late_mean = late.iter().sum::<f64>() / late.len() as f64;
            let centered_late = late
                .iter()
                .map(|value| value - late_mean)
                .collect::<Vec<_>>();
            let denominator = centered_late.iter().map(|value| value * value).sum::<f64>();
            if denominator <= 1e-12 {
                break;
            }
            let gain = early
                .iter()
                .zip(&centered_late)
                .map(|(early, late)| (early - early_mean) * late)
                .sum::<f64>()
                / denominator;
            let residual = early
                .iter()
                .zip(&centered_late)
                .map(|(early, late)| early - early_mean - gain * late)
                .collect::<Vec<_>>();
            let mut rows = Vec::with_capacity(points.len());
            for (index, (_, _, source_y, source_x)) in points.iter().enumerate() {
                let sampled_gradient_x = bilinear(gradient_x.view(), *source_y, *source_x)? * gain;
                let sampled_gradient_y = bilinear(gradient_y.view(), *source_y, *source_x)? * gain;
                let gradient_angle = sampled_gradient_y * (*source_x - center - translation_x)
                    - sampled_gradient_x * (*source_y - center - translation_y);
                rows.push([
                    gradient_angle,
                    sampled_gradient_x,
                    sampled_gradient_y,
                    centered_late[index],
                    1.0,
                ]);
            }
            let Some(update) = least_squares_first_three(&rows, &residual) else {
                break;
            };
            let delta_angle = update[0].to_degrees().clamp(-0.75, 0.75);
            let delta_x = update[1].clamp(-2.0, 2.0);
            let delta_y = update[2].clamp(-2.0, 2.0);
            let mut improved = false;
            for step in [1.0, 0.5, 0.25] {
                let trial_angle =
                    (best_angle + step * delta_angle).clamp(-maximum_angle, maximum_angle);
                let trial_x = translation_x + step * delta_x;
                let trial_y = translation_y + step * delta_y;
                let correlation = score_angle(trial_angle, trial_x, trial_y)?;
                if correlation > best_correlation + 1e-10 {
                    best_angle = trial_angle;
                    translation_x = trial_x;
                    translation_y = trial_y;
                    best_correlation = correlation;
                    improved = true;
                    break;
                }
            }
            if !improved || delta_angle.abs().max(delta_x.abs()).max(delta_y.abs()) < 1e-3 {
                break;
            }
        }
    }
    if best_angle.abs() >= maximum_angle - 1e-6 {
        return Ok(DerotationEstimate {
            rate_deg_per_min: 0.0,
            total_deg: 0.0,
            duration_sec: duration,
            correlation: best_correlation,
            method: "场旋估值到达自动搜索上限，请使用手动速率".to_string(),
            usable: false,
        });
    }
    let rate_deg_per_min = best_angle / delta_minutes;
    let total_deg = rate_deg_per_min * (duration / 60.0);
    report(
        progress_cb.as_deref(),
        100,
        &format!("测算场旋速率: {rate_deg_per_min:+.3}°/min (全程 {total_deg:+.3}°)"),
    );
    Ok(DerotationEstimate {
        rate_deg_per_min,
        total_deg,
        duration_sec: duration,
        correlation: best_correlation,
        method: "自动图像相关性测算".to_string(),
        usable: true,
    })
}

fn luminance_mean(result: &crate::drizzle::DrizzleResult) -> Array2<f64> {
    let shape = result.image_0to1.shape();
    if shape.len() == 3 {
        let (height, width, channels) = (shape[0], shape[1], shape[2]);
        Array2::from_shape_fn((height, width), |(y, x)| {
            (0..channels)
                .map(|channel| f64::from(result.image_0to1[[y, x, channel]]))
                .sum::<f64>()
                / channels as f64
        })
    } else {
        Array2::from_shape_fn((shape[0], shape[1]), |(y, x)| {
            f64::from(result.image_0to1[[y, x]])
        })
    }
}

fn lunar_rotation_stack(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    indices: &[usize],
    is_color: bool,
    size: usize,
    cancel_flag: Option<&CancelFlag>,
) -> CoreResult<(Array2<f64>, Array2<bool>)> {
    let height = dataset.crop_h;
    let width = dataset.crop_w;
    let raw_step = 0.5_f64.max(height.max(width) as f64 / (0.86 * size as f64));
    let mut bin_size = (raw_step as usize).max(1);
    if is_color {
        bin_size = ((bin_size / 2) * 2).max(2);
    }
    let mut bin_height = height / bin_size;
    let mut bin_width = width / bin_size;
    if bin_height.min(bin_width) < 2 {
        bin_size = if is_color { 2 } else { 1 };
        bin_height = height / bin_size;
        bin_width = width / bin_size;
    }
    let offsets = (0..size)
        .map(|index| (index as f64 - size as f64 / 2.0) * (raw_step / bin_size as f64))
        .collect::<Vec<_>>();
    let bin_center = (bin_size as f64 - 1.0) / 2.0;
    let mut accumulator = Array2::<f64>::zeros((size, size));
    let mut coverage = Array2::<usize>::zeros((size, size));
    let MonoStack::F32(crops) = &dataset.crops;
    for frame_index in indices {
        check_cancel(cancel_flag)?;
        let source_frame = crops.frame(*frame_index)?;
        let frame =
            source_frame.slice(ndarray::s![..bin_height * bin_size, ..bin_width * bin_size]);
        let mut binned = Array2::<f64>::zeros((bin_height, bin_width));
        for y in 0..bin_height {
            for x in 0..bin_width {
                let mut sum = 0.0;
                for dy in 0..bin_size {
                    for dx in 0..bin_size {
                        sum += f64::from(frame[(y * bin_size + dy, x * bin_size + dx)]);
                    }
                }
                binned[(y, x)] = sum / (bin_size * bin_size) as f64;
            }
        }
        let center_x =
            alignment.shifts_xy[*frame_index][0] - f64::from(dataset.origins[*frame_index][0]);
        let center_y =
            alignment.shifts_xy[*frame_index][1] - f64::from(dataset.origins[*frame_index][1]);
        let alpha = alignment.alphas[*frame_index].max(1e-3);
        for oy in 0..size {
            let source_y = offsets[oy] + (center_y - bin_center) / bin_size as f64;
            if !(0.0..=(bin_height - 1) as f64).contains(&source_y) {
                continue;
            }
            for ox in 0..size {
                let source_x = offsets[ox] + (center_x - bin_center) / bin_size as f64;
                if !(0.0..=(bin_width - 1) as f64).contains(&source_x) {
                    continue;
                }
                accumulator[(oy, ox)] += bilinear(binned.view(), source_y, source_x)? / alpha;
                coverage[(oy, ox)] += 1;
            }
        }
    }
    let valid = coverage.mapv(|value| value > 0);
    let valid_values = accumulator
        .iter()
        .zip(valid.iter())
        .filter_map(|(value, valid)| valid.then_some(*value))
        .collect::<Vec<_>>();
    let background = crate::numeric::percentile(&valid_values, 0.10);
    for (value, count) in accumulator.iter_mut().zip(coverage.iter()) {
        if *count > 0 {
            *value = *value / *count as f64 - background;
        }
    }
    Ok((accumulator, valid))
}

fn mean_time(timestamps: &[f64], indices: &[usize]) -> f64 {
    indices.iter().map(|index| timestamps[*index]).sum::<f64>() / indices.len() as f64
}

fn report(callback: Option<&ProgressCallback>, percent: u8, message: &str) {
    if let Some(callback) = callback {
        callback(percent, message);
    }
}

fn check_cancel(callback: Option<&CancelFlag>) -> CoreResult<()> {
    if callback.is_some_and(|callback| callback()) {
        Err(CoreError::Interrupted)
    } else {
        Ok(())
    }
}

fn least_squares_first_three(rows: &[[f64; 5]], residuals: &[f64]) -> Option<[f64; 3]> {
    if rows.len() != residuals.len() || rows.is_empty() {
        return None;
    }
    let mut normal = [[0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];
    for (row, residual) in rows.iter().zip(residuals) {
        for i in 0..5 {
            rhs[i] += row[i] * residual;
            for j in 0..5 {
                normal[i][j] += row[i] * row[j];
            }
        }
    }
    for pivot in 0..5 {
        let best = (pivot..5).max_by(|left, right| {
            normal[*left][pivot]
                .abs()
                .total_cmp(&normal[*right][pivot].abs())
        })?;
        if normal[best][pivot].abs() < 1e-15 {
            return None;
        }
        if best != pivot {
            normal.swap(best, pivot);
            rhs.swap(best, pivot);
        }
        let divisor = normal[pivot][pivot];
        for value in &mut normal[pivot][pivot..] {
            *value /= divisor;
        }
        rhs[pivot] /= divisor;
        let pivot_values = normal[pivot];
        for row in 0..5 {
            if row == pivot {
                continue;
            }
            let factor = normal[row][pivot];
            if factor == 0.0 {
                continue;
            }
            for (value, pivot_value) in normal[row][pivot..].iter_mut().zip(&pivot_values[pivot..])
            {
                *value -= factor * pivot_value;
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    Some([rhs[0], rhs[1], rhs[2]])
}

#[cfg(test)]
mod tests {
    use super::{calc_altaz_rate_deg_per_min, estimate_field_rotation};
    use crate::{BayerPattern, ExtractedDataset, MonoStack, TargetMode, Tensor3, align_and_score};

    #[test]
    fn formula_clamps_near_zenith() {
        let rate = calc_altaz_rate_deg_per_min(30.0, 90.0, 180.0);
        assert!(rate.is_finite());
        assert!(rate.abs() > 100.0);
    }

    #[test]
    fn lunar_rotation_recovers_known_rate() {
        let rate = 3.0;
        let frames = 24;
        let size = 128;
        let mut storage = Tensor3::<f32>::zeros(frames, size, size).expect("storage");
        for frame in 0..frames {
            let timestamp = 60.0 * frame as f64 / (frames - 1) as f64;
            let angle = (rate * timestamp / 60.0).to_radians();
            let (sine, cosine) = angle.sin_cos();
            for ((y, x), value) in storage.frame_mut(frame).expect("frame").indexed_iter_mut() {
                let px = x as f64 - 64.0;
                let py = y as f64 - 64.0;
                let u = cosine * px + sine * py;
                let v = -sine * px + cosine * py;
                *value = (0.52 * (-((u - 24.0).powi(2) + (v - 12.0).powi(2)) / 72.0).exp()
                    + 0.72
                        * (-(((u + 19.0).powi(2) / 36.0 + (v - 16.0).powi(2) / 49.0) / 2.0)).exp()
                    + 0.31
                        * (-(((u + 11.0).powi(2) / 49.0 + (v + 17.0).powi(2) / 25.0) / 2.0)).exp())
                    as f32;
            }
        }
        let timestamps = (0..frames)
            .map(|index| 60.0 * index as f64 / (frames - 1) as f64)
            .collect::<Vec<_>>();
        let centroids = vec![[64.0, 64.0]; frames];
        let dataset = ExtractedDataset {
            source_path: "synthetic".into(),
            mode: TargetMode::Lunar,
            is_color: true,
            bayer_pattern: BayerPattern::Rggb,
            crop_size: size,
            raw_max: 1.0,
            frame_names: (0..frames).map(|index| index.to_string()).collect(),
            crops: MonoStack::F32(storage),
            rgb_crops: None,
            origins: vec![[0, 0]; frames],
            centroids: centroids.clone(),
            timestamps_sec: timestamps.clone(),
            fluxes: vec![1.0; frames],
            peaks: vec![1.0; frames],
            sharp_raw: vec![1.0; frames],
            sharp_norm: vec![1.0; frames],
            lap_norm: vec![1.0; frames],
            included: vec![true; frames],
            exclude_reasons: vec![String::new(); frames],
            bg_vals: vec![vec![0.0; 4]; frames],
            static_masks: None,
            static_centers: Vec::new(),
            sensor_width: size,
            sensor_height: size,
            crop_h: size,
            crop_w: size,
            rgb_bg_vals: None,
        };
        let alignment = align_and_score(&dataset, 0, None, None).expect("alignment");
        let estimate =
            estimate_field_rotation(&dataset, &alignment, false, BayerPattern::Rggb, None, None)
                .expect("rotation estimate");
        assert!(
            (estimate.rate_deg_per_min - rate).abs() <= 0.12,
            "{estimate:?}"
        );
    }
}
