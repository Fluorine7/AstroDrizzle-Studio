use ndarray::ArrayView2;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;

use crate::{CoreError, CoreResult};

pub fn median(values: &[f64]) -> f64 {
    percentile(values, 0.5)
}

/// NumPy's pairwise float64 summation order.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    const BLOCK_SIZE: usize = 128;
    let length = values.len();
    if length < 8 {
        let mut result = -0.0;
        for value in values {
            result += *value;
        }
        return result;
    }
    if length <= BLOCK_SIZE {
        let mut accumulators = std::array::from_fn::<_, 8, _>(|index| values[index]);
        let mut index = 8;
        let rounded = length - length % 8;
        while index < rounded {
            for lane in 0..8 {
                accumulators[lane] += values[index + lane];
            }
            index += 8;
        }
        let mut result = ((accumulators[0] + accumulators[1])
            + (accumulators[2] + accumulators[3]))
            + ((accumulators[4] + accumulators[5]) + (accumulators[6] + accumulators[7]));
        while index < length {
            result += values[index];
            index += 1;
        }
        return result;
    }
    let mut split = length / 2;
    split -= split % 8;
    pairwise_sum(&values[..split]) + pairwise_sum(&values[split..])
}

pub fn percentile(values: &[f64], quantile: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let position = quantile.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let fraction = position - lower as f64;
        sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction
    }
}

pub fn median_filtered(values: impl IntoIterator<Item = f64>) -> f64 {
    median(&values.into_iter().collect::<Vec<_>>())
}

/// Match `numpy.linspace(0, count - 1, target, dtype=int)`.
pub fn linspace_indices(count: usize, target: usize) -> Vec<usize> {
    if count == 0 || target == 0 {
        return Vec::new();
    }
    if target == 1 {
        return vec![0];
    }
    (0..target)
        .map(|index| ((index as f64 * (count - 1) as f64) / (target - 1) as f64).floor() as usize)
        .collect()
}

pub fn hanning(length: usize) -> Vec<f64> {
    if length <= 1 {
        return vec![1.0; length];
    }
    (0..length)
        .map(|index| 0.5 - 0.5 * (2.0 * PI * index as f64 / (length - 1) as f64).cos())
        .collect()
}

/// Subpixel phase correlation returning `(dx, dy)` for moving relative to reference.
pub fn phase_correlation_2d(
    reference: ArrayView2<'_, f64>,
    moving: ArrayView2<'_, f64>,
) -> CoreResult<(f64, f64)> {
    let (height, width) = reference.dim();
    if (height, width) != moving.dim() {
        return Err(CoreError::invalid_data(
            "phase-correlation image dimensions differ",
        ));
    }
    if height < 8 || width < 8 {
        return Ok((0.0, 0.0));
    }

    let reference_mean = reference.mean().unwrap_or(0.0);
    let moving_mean = moving.mean().unwrap_or(0.0);
    let window_y = hanning(height);
    let window_x = hanning(width);
    let mut reference_complex = reference
        .indexed_iter()
        .map(|((y, x), value)| {
            Complex::new((*value - reference_mean) * window_y[y] * window_x[x], 0.0)
        })
        .collect::<Vec<_>>();
    let mut moving_complex = moving
        .indexed_iter()
        .map(|((y, x), value)| {
            Complex::new((*value - moving_mean) * window_y[y] * window_x[x], 0.0)
        })
        .collect::<Vec<_>>();

    let mut planner = FftPlanner::new();
    fft2(&mut reference_complex, height, width, &mut planner, false);
    fft2(&mut moving_complex, height, width, &mut planner, false);

    let mut cross_power = vec![Complex::new(0.0, 0.0); height * width];
    for y in 0..height {
        let fy = signed_frequency(y, height);
        for x in 0..width {
            let fx = signed_frequency(x, width);
            let low_pass = (-0.5 * (fy * fy + fx * fx) / (0.28_f64 * 0.28)).exp();
            let cross = moving_complex[y * width + x] * reference_complex[y * width + x].conj();
            let magnitude = cross.norm();
            cross_power[y * width + x] = cross / magnitude.max(1e-9) * low_pass;
        }
    }
    fft2(&mut cross_power, height, width, &mut planner, true);
    let normalization = 1.0 / (height * width) as f64;
    for value in &mut cross_power {
        *value *= normalization;
    }

    let mut peak_index = 0;
    let mut peak_value = f64::NEG_INFINITY;
    for (index, value) in cross_power.iter().enumerate() {
        if value.re > peak_value {
            peak_value = value.re;
            peak_index = index;
        }
    }
    let iy = peak_index / width;
    let ix = peak_index % width;
    let ym = cross_power[((iy + height - 1) % height) * width + ix].re;
    let y0 = cross_power[iy * width + ix].re;
    let yp = cross_power[((iy + 1) % height) * width + ix].re;
    let xm = cross_power[iy * width + (ix + width - 1) % width].re;
    let x0 = cross_power[iy * width + ix].re;
    let xp = cross_power[iy * width + (ix + 1) % width].re;
    let denominator_y = ym - 2.0 * y0 + yp;
    let denominator_x = xm - 2.0 * x0 + xp;
    let dy_sub = if denominator_y.abs() > 1e-12 {
        (0.5 * (ym - yp) / denominator_y).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let dx_sub = if denominator_x.abs() > 1e-12 {
        (0.5 * (xm - xp) / denominator_x).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let signed_y = if iy > height / 2 {
        iy as f64 - height as f64
    } else {
        iy as f64
    };
    let signed_x = if ix > width / 2 {
        ix as f64 - width as f64
    } else {
        ix as f64
    };
    Ok((signed_x + dx_sub, signed_y + dy_sub))
}

pub fn fft2_forward(data: &mut [Complex<f64>], height: usize, width: usize) {
    let mut planner = FftPlanner::new();
    fft2(data, height, width, &mut planner, false);
}

pub fn fft2_inverse_normalized(data: &mut [Complex<f64>], height: usize, width: usize) {
    let mut planner = FftPlanner::new();
    fft2(data, height, width, &mut planner, true);
    let scale = 1.0 / (height * width) as f64;
    for value in data {
        *value *= scale;
    }
}

fn signed_frequency(index: usize, length: usize) -> f64 {
    let value = if index > length / 2 {
        index as f64 - length as f64
    } else {
        index as f64
    };
    value / length as f64
}

fn fft2(
    data: &mut [Complex<f64>],
    height: usize,
    width: usize,
    planner: &mut FftPlanner<f64>,
    inverse: bool,
) {
    let row_fft = if inverse {
        planner.plan_fft_inverse(width)
    } else {
        planner.plan_fft_forward(width)
    };
    for row in data.chunks_exact_mut(width) {
        row_fft.process(row);
    }

    let column_fft = if inverse {
        planner.plan_fft_inverse(height)
    } else {
        planner.plan_fft_forward(height)
    };
    let mut column = vec![Complex::new(0.0, 0.0); height];
    for x in 0..width {
        for y in 0..height {
            column[y] = data[y * width + x];
        }
        column_fft.process(&mut column);
        for y in 0..height {
            data[y * width + x] = column[y];
        }
    }
}

pub fn bilinear(image: ArrayView2<'_, f64>, y: f64, x: f64) -> CoreResult<f64> {
    let (height, width) = image.dim();
    if height == 0 || width == 0 {
        return Err(CoreError::invalid_data("cannot sample an empty image"));
    }
    let y0 = y.floor() as isize;
    let x0 = x.floor() as isize;
    let wy = y - y0 as f64;
    let wx = x - x0 as f64;
    let y0c = y0.clamp(0, height as isize - 1) as usize;
    let y1c = (y0 + 1).clamp(0, height as isize - 1) as usize;
    let x0c = x0.clamp(0, width as isize - 1) as usize;
    let x1c = (x0 + 1).clamp(0, width as isize - 1) as usize;
    Ok((1.0 - wy) * (1.0 - wx) * image[(y0c, x0c)]
        + (1.0 - wy) * wx * image[(y0c, x1c)]
        + wy * (1.0 - wx) * image[(y1c, x0c)]
        + wy * wx * image[(y1c, x1c)])
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::{linspace_indices, pairwise_sum, percentile, phase_correlation_2d};

    #[test]
    fn percentile_matches_numpy_linear_interpolation() {
        assert!((percentile(&[0.0, 10.0, 20.0, 30.0], 0.5) - 15.0).abs() < 1e-12);
        assert!((percentile(&[0.0, 10.0, 20.0], 0.25) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn pairwise_sum_matches_numpy_float64_order() {
        let values = (0..300)
            .map(|index| (index as f64 * 0.17).cos())
            .collect::<Vec<_>>();
        assert_eq!(pairwise_sum(&values), 4.061947975520788);

        let values = (0..4096)
            .map(|index| (index as f64 * 0.17).cos())
            .collect::<Vec<_>>();
        assert_eq!(pairwise_sum(&values), -4.98613108394882);
    }

    #[test]
    fn linspace_indices_match_numpy_integer_cast() {
        assert_eq!(
            linspace_indices(1000, 15),
            vec![
                0, 71, 142, 214, 285, 356, 428, 499, 570, 642, 713, 784, 856, 927, 999
            ]
        );
    }

    #[test]
    fn phase_correlation_recovers_translation() {
        let mut reference = Array2::<f64>::zeros((64, 64));
        reference[(30, 28)] = 10.0;
        reference[(31, 28)] = 5.0;
        let mut moving = Array2::<f64>::zeros((64, 64));
        moving[(32, 31)] = 10.0;
        moving[(33, 31)] = 5.0;
        let (dx, dy) =
            phase_correlation_2d(reference.view(), moving.view()).expect("phase correlation");
        assert!((dx - 3.0).abs() < 0.25, "dx={dx}");
        assert!((dy - 2.0).abs() < 0.25, "dy={dy}");
    }
}
