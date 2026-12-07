//! Empirical PSF width in output pixels, with a sampling-floor fallback.

use std::collections::HashSet;
use std::f64::consts::{PI, SQRT_2};

use ndarray::{Array2, ArrayView2, ArrayViewD, Axis, Ix2, Ix3, s};

use crate::numeric::{median, percentile};
use crate::sky::border_connected;
use crate::{CoreError, CoreResult};

const SIGMA_TO_FWHM: f64 = 2.354_820_045_030_949_3;
const PROFILE_STEP: f64 = 0.25;
const MIN_WEIGHT: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FwhmMethod {
    PointSource,
    EdgeEsf,
    Theoretical,
}

impl FwhmMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PointSource => "point_source",
            Self::EdgeEsf => "edge_esf",
            Self::Theoretical => "theoretical",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FwhmKernel {
    Gaussian,
    Square,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FwhmOptions {
    /// Ratio of output pixels to native pixels.
    pub scale: f64,
    pub kernel: FwhmKernel,
    /// Gaussian sigma or square drop width in native pixels.
    pub param: f64,
    /// Try an outer-limb fit before an isolated point-source fit.
    pub prefer_limb: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FwhmEstimate {
    pub width_px: f64,
    pub method: FwhmMethod,
    pub floor_px: f64,
    pub detail: String,
}

/// Measure the output PSF from linear mono (HW) or RGB (HWC) image data.
/// RGB limb fits use green and point-source fits use the mean of all channels.
/// An optional weight map can be HW or, for RGB images, HWC.
pub fn measure_empirical_fwhm<T: Copy + Into<f64>>(
    image: ArrayViewD<'_, T>,
    weight: Option<ArrayViewD<'_, T>>,
    options: FwhmOptions,
) -> CoreResult<FwhmEstimate> {
    let FwhmOptions {
        scale,
        kernel,
        param,
        prefer_limb,
    } = options;
    if !scale.is_finite() || scale <= 0.0 || !param.is_finite() || param < 0.0 {
        return Err(CoreError::invalid_data(
            "invalid PSF scale or kernel parameter",
        ));
    }
    let native_pixel_sigma = 12.0_f64.sqrt();
    let kernel_sigma = match kernel {
        FwhmKernel::Gaussian => param * scale,
        FwhmKernel::Square => param * scale / native_pixel_sigma,
    };
    let floor = SIGMA_TO_FWHM * (scale / native_pixel_sigma).hypot(kernel_sigma);
    if !floor.is_finite() {
        return Err(CoreError::invalid_data("PSF sampling floor is not finite"));
    }

    let rgb = image
        .view()
        .into_dimensionality::<Ix3>()
        .ok()
        .filter(|view| view.len_of(Axis(2)) == 3);
    let luminance = match &rgb {
        Some(rgb) => rgb.index_axis(Axis(2), 1),
        None => image
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| CoreError::invalid_data("PSF image must be HW or RGB HWC"))?,
    };
    let weight_rgb = weight.as_ref().and_then(|view| {
        let rgb = rgb.as_ref()?;
        let weight = view.view().into_dimensionality::<Ix3>().ok()?;
        (weight.dim() == rgb.dim()).then_some(weight)
    });
    let weight_plane = match (&weight, &weight_rgb) {
        (_, Some(weight)) => Some(weight.index_axis(Axis(2), 1)),
        (Some(weight), None) => Some(
            weight
                .view()
                .into_dimensionality::<Ix2>()
                .ok()
                .filter(|view| view.dim() == luminance.dim())
                .ok_or_else(|| {
                    CoreError::invalid_data("PSF weight map shape differs from image")
                })?,
        ),
        (None, None) => None,
    };

    let floor_detail = format!("像元响应与投影核的高斯等效下限 {floor:.2} px");
    let methods = if prefer_limb {
        [FwhmMethod::EdgeEsf, FwhmMethod::PointSource]
    } else {
        [FwhmMethod::PointSource, FwhmMethod::EdgeEsf]
    };
    let mut below_floor = None;
    for method in methods {
        let measured = if method == FwhmMethod::EdgeEsf {
            measure_edge_normal_fwhm(luminance, scale, weight_plane)
        } else {
            let (y, x, height, width) = point_source_tile(luminance);
            let tile = match &rgb {
                Some(rgb) => rgb
                    .slice(s![y..y + height, x..x + width, ..])
                    .map_axis(Axis(2), |channels| {
                        channels.iter().map(|&value| value.into()).sum::<f64>() / 3.0
                    }),
                None => luminance
                    .slice(s![y..y + height, x..x + width])
                    .mapv(Into::into),
            };
            detect_point_source_fwhm(tile.view(), scale, (x, y))
        };
        if let Some((width_px, detail)) = measured {
            if width_px >= floor {
                return Ok(FwhmEstimate {
                    width_px,
                    method,
                    floor_px: floor,
                    detail: format!("{detail} · {floor_detail}"),
                });
            }
            below_floor = Some(format!(
                "{floor_detail}，拟合值 {width_px:.2} px 低于下限 · {detail}"
            ));
        }
    }

    Ok(FwhmEstimate {
        width_px: floor,
        method: FwhmMethod::Theoretical,
        floor_px: floor,
        detail: below_floor
            .unwrap_or_else(|| format!("{floor_detail}，未取得有效的点源或外缘拟合")),
    })
}

fn point_source_tile<T: Copy + Into<f64>>(
    luminance: ArrayView2<'_, T>,
) -> (usize, usize, usize, usize) {
    let (height, width) = luminance.dim();
    if luminance.len() <= 2_000_000 {
        return (0, 0, height, width);
    }
    let tile_height = height.min(1024);
    let tile_width = width.min(1024);
    let step = (height.min(width) / 256).max(2);
    let decimated = luminance.slice(s![..;step, ..;step]);
    let (h, w) = decimated.dim();
    let mut peak = f64::NEG_INFINITY;
    let mut center = (step, step);
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let gy = decimated[(y + 1, x)].into() - decimated[(y - 1, x)].into();
            let gx = decimated[(y, x + 1)].into() - decimated[(y, x - 1)].into();
            let strength = gy.hypot(gx);
            if strength > peak {
                peak = strength;
                center = (y * step, x * step);
            }
        }
    }
    let y = center
        .0
        .saturating_sub(tile_height / 2)
        .min(height - tile_height);
    let x = center
        .1
        .saturating_sub(tile_width / 2)
        .min(width - tile_width);
    (y, x, tile_height, tile_width)
}

struct GaussianFit {
    amplitude: f64,
    x: f64,
    y: f64,
    major: f64,
    minor: f64,
    r2: f64,
}

impl GaussianFit {
    fn width(&self) -> f64 {
        (self.major * self.minor).sqrt()
    }
}

fn fit_2d_gaussian_lm(patch: ArrayView2<'_, f64>, annulus_median: f64) -> Option<GaussianFit> {
    let radius = patch.nrows() / 2;
    let amplitude = patch[(radius, radius)] - annulus_median;
    if amplitude <= 0.0 {
        return None;
    }

    let radius = radius as f64;
    let samples: Vec<_> = patch
        .indexed_iter()
        .map(|((y, x), &value)| (x as f64 - radius, y as f64 - radius, value))
        .collect();
    let core: Vec<_> = samples
        .iter()
        .map(|&(x, y, value)| (x, y, value - annulus_median))
        .filter(|&(x, y, weight)| x.hypot(y) <= 0.65 * radius && weight > 0.2 * amplitude)
        .collect();
    let total: f64 = core.iter().map(|&(_, _, weight)| weight).sum();
    if core.len() < 4 || total <= 1e-18 {
        return None;
    }
    let x0 = core.iter().map(|&(x, _, weight)| x * weight).sum::<f64>() / total;
    let y0 = core.iter().map(|&(_, y, weight)| y * weight).sum::<f64>() / total;
    let var_x = core
        .iter()
        .map(|&(x, _, w)| (x - x0).powi(2) * w)
        .sum::<f64>()
        / total;
    let var_y = core
        .iter()
        .map(|&(_, y, w)| (y - y0).powi(2) * w)
        .sum::<f64>()
        / total;
    let mut params = [
        amplitude,
        annulus_median,
        x0,
        y0,
        1.0 / var_x.max(0.3),
        0.0,
        1.0 / var_y.max(0.3),
    ];

    let mut damping = 1e-3;
    for _ in 0..25 {
        let [amplitude, background, x0, y0, a, b, c] = params;
        let mut hessian = [[0.0; 7]; 7];
        let mut gradient = [0.0; 7];
        let mut cost = 0.0;
        for &(x, y, value) in &samples {
            let (dx, dy) = (x - x0, y - y0);
            let exp = gaussian_exponent(a, b, c, dx, dy);
            let signal = amplitude * exp;
            let residual = value - (signal + background);
            cost += residual * residual;
            let jac = [
                exp,
                1.0,
                signal * (a * dx + b * dy),
                signal * (b * dx + c * dy),
                -0.5 * signal * dx * dx,
                -signal * dx * dy,
                -0.5 * signal * dy * dy,
            ];
            for (i, &entry) in jac.iter().enumerate() {
                gradient[i] += entry * residual;
                for (elem, &other) in hessian[i][..=i].iter_mut().zip(&jac) {
                    *elem += entry * other;
                }
            }
        }

        for i in 0..7 {
            for j in 0..i {
                hessian[j][i] = hessian[i][j];
            }
            hessian[i][i] += damping * hessian[i][i].max(1e-6);
        }
        let Some(delta) = solve_7x7(hessian, gradient) else {
            break;
        };
        let next = std::array::from_fn(|i| params[i] + delta[i]);
        let [amplitude, _, _, _, a, b, c] = next;
        if amplitude <= 0.0 || a <= 1e-4 || c <= 1e-4 || a * c - b * b <= 1e-6 {
            damping *= 10.0;
            continue;
        }
        let new_cost = gaussian_cost(&samples, next);
        if new_cost < cost {
            params = next;
            damping = (damping * 0.3).max(1e-7);
            if (cost - new_cost) / cost.max(1e-18) < 1e-8 {
                break;
            }
        } else {
            damping *= 5.0;
        }
    }

    let [amplitude, _, x, y, a, b, c] = params;
    let midpoint = (a + c) * 0.5;
    let spread = ((a - c) * 0.5).hypot(b);
    let (lo, hi) = (midpoint - spread, midpoint + spread);
    if lo <= 0.0 || !hi.is_finite() {
        return None;
    }
    let average = samples.iter().map(|&(_, _, value)| value).sum::<f64>() / samples.len() as f64;
    let variation = samples
        .iter()
        .map(|&(_, _, value)| (value - average).powi(2))
        .sum::<f64>();
    // Match the point-source fit's conversion constant in the Python reference.
    let sigma_to_fwhm = 2.354_820_045;
    Some(GaussianFit {
        amplitude,
        x,
        y,
        major: sigma_to_fwhm / lo.sqrt(),
        minor: sigma_to_fwhm / hi.sqrt(),
        r2: 1.0 - gaussian_cost(&samples, params) / variation.max(1e-18),
    })
}

fn gaussian_exponent(a: f64, b: f64, c: f64, dx: f64, dy: f64) -> f64 {
    (-0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy).clamp(-50.0, 50.0)).exp()
}

fn gaussian_cost(samples: &[(f64, f64, f64)], params: [f64; 7]) -> f64 {
    let [amplitude, background, x0, y0, a, b, c] = params;
    samples
        .iter()
        .map(|&(x, y, value)| {
            (value - (amplitude * gaussian_exponent(a, b, c, x - x0, y - y0) + background)).powi(2)
        })
        .sum()
}

fn solve_7x7(mut matrix: [[f64; 7]; 7], mut rhs: [f64; 7]) -> Option<[f64; 7]> {
    for column in 0..7 {
        let pivot = (column..7)
            .max_by(|&i, &j| matrix[i][column].abs().total_cmp(&matrix[j][column].abs()))?;
        if matrix[pivot][column] == 0.0 || !matrix[pivot][column].is_finite() {
            return None;
        }
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        let pivot_row = matrix[column];
        for row in column + 1..7 {
            let factor = matrix[row][column] / pivot_row[column];
            for (value, &pivot_value) in matrix[row][column + 1..]
                .iter_mut()
                .zip(&pivot_row[column + 1..])
            {
                *value -= factor * pivot_value;
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    for row in (0..7).rev() {
        let known: f64 = matrix[row][row + 1..]
            .iter()
            .zip(&rhs[row + 1..])
            .map(|(&a, &x)| a * x)
            .sum();
        rhs[row] = (rhs[row] - known) / matrix[row][row];
    }
    Some(rhs)
}

fn detect_point_source_fwhm(
    luminance: ArrayView2<'_, f64>,
    scale: f64,
    origin: (usize, usize),
) -> Option<(f64, String)> {
    let (height, width) = luminance.dim();
    let nominal_radius = (4.5 * scale).round_ties_even() as usize;
    let margin = nominal_radius.max(8).min(height.min(width) / 6);
    let radius = nominal_radius.max(6).min(margin);
    if height < 2 * margin + 4 || width < 2 * margin + 4 || radius < 4 {
        return None;
    }
    let inner = luminance.slice(s![margin..height - margin, margin..width - margin]);
    let values: Vec<_> = inner.iter().copied().collect();
    if values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let background = median(&values);
    let deviations = values
        .iter()
        .map(|&v| (v - background).abs())
        .collect::<Vec<_>>();
    let mut noise = 1.4826 * median(&deviations);
    if noise <= 1e-12 {
        let cutoff = percentile(&values, 0.70);
        let low = values
            .iter()
            .copied()
            .filter(|&v| v <= cutoff)
            .collect::<Vec<_>>();
        noise = stddev(&low).max(1e-9);
    }
    let peak = values.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if peak <= background {
        return None;
    }
    let threshold = background + (10.0 * noise).max(0.0012 * (peak - background));

    let smoothed_x = Array2::from_shape_fn((height, width), |(y, x)| {
        0.25 * luminance[(y, x.saturating_sub(1))]
            + 0.5 * luminance[(y, x)]
            + 0.25 * luminance[(y, (x + 1).min(width - 1))]
    });
    let smoothed = Array2::from_shape_fn((height, width), |(y, x)| {
        0.25 * smoothed_x[(y.saturating_sub(1), x)]
            + 0.5 * smoothed_x[(y, x)]
            + 0.25 * smoothed_x[((y + 1).min(height - 1), x)]
    });
    let mut candidates = Vec::new();
    for y in margin..height - margin {
        for x in margin..width - margin {
            let level = smoothed[(y, x)];
            if level <= threshold {
                continue;
            }
            let nearby = smoothed.slice(s![y - 1..=y + 1, x - 1..=x + 1]);
            if nearby.iter().all(|&v| level >= v)
                && nearby.iter().filter(|&&v| v >= 0.995 * level).count() < 4
            {
                candidates.push((level, y, x));
            }
        }
    }
    candidates.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| (b.1, b.2).cmp(&(a.1, a.2)))
    });

    let local = ((2.5 * scale).round_ties_even() as usize)
        .max(3)
        .min(margin);
    let peaks = candidates.into_iter().take(400).filter(|&(level, y, x)| {
        smoothed
            .slice(s![y - local..=y + local, x - local..=x + local])
            .iter()
            .all(|&v| level >= v)
    });
    let mut hits = Vec::new();
    let radius_f64 = radius as f64;
    let annulus: Vec<_> = (0..=2 * radius)
        .flat_map(|y| (0..=2 * radius).map(move |x| (y, x)))
        .filter(|&(y, x)| {
            let distance = (y as f64 - radius_f64).hypot(x as f64 - radius_f64);
            (0.70 * radius_f64..=0.98 * radius_f64).contains(&distance)
        })
        .collect();
    for (_, y, x) in peaks.take(40) {
        if y <= radius || x <= radius || y + radius + 1 >= height || x + radius + 1 >= width {
            continue;
        }
        let patch = luminance.slice(s![y - radius..=y + radius, x - radius..=x + radius]);
        if patch.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let samples: Vec<_> = annulus.iter().map(|&index| patch[index]).collect();
        let background = median(&samples);
        let peak = patch[(radius, radius)];
        let signal = peak - background;
        if signal < (8.0 * noise).max(1e-6)
            || patch.iter().filter(|&&v| v >= 0.995 * peak).count() >= 4
            || samples.iter().copied().fold(f64::NEG_INFINITY, f64::max) - background
                > 0.25 * signal
            || percentile(&samples, 0.90) - background > 0.12 * signal
        {
            continue;
        }
        if let Some(fit) = fit_2d_gaussian_lm(patch, background)
            && fit.r2 >= 0.92
            && fit.x.abs() <= 1.5
            && fit.y.abs() <= 1.5
            && fit.minor >= 0.9 * scale
            && fit.major <= 5.5 * scale
            && fit.major / fit.minor.max(1e-9) <= 1.65
            && fit.amplitude >= 8.0 * noise
        {
            hits.push((fit, y + origin.1, x + origin.0));
        }
    }

    hits.sort_by(|a, b| b.0.amplitude.total_cmp(&a.0.amplitude));
    let (best, y, x) = hits.first()?;
    if hits.len() == 1 {
        let (major, minor, r2) = (best.major, best.minor, best.r2);
        return Some((
            best.width(),
            format!("点源实测 (x={x}, y={y}, {major:.2}×{minor:.2} px, R²={r2:.4})"),
        ));
    }
    let widths: Vec<_> = hits
        .iter()
        .take(5)
        .take_while(|(fit, _, _)| fit.amplitude >= 0.35 * best.amplitude)
        .map(|(fit, _, _)| fit.width())
        .collect();
    let width = median(&widths);
    Some((
        width,
        format!("点源实测 ({} 颗星/卫星, 中值 {width:.2} px)", widths.len()),
    ))
}

fn stddev(values: &[f64]) -> f64 {
    let average = values.iter().sum::<f64>() / values.len() as f64;
    (values.iter().map(|&v| (v - average).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

fn cubic_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

fn bicubic_sample_2d<T: Copy + Into<f64>>(image: ArrayView2<'_, T>, y: f64, x: f64) -> f64 {
    let (height, width) = image.dim();
    let (iy, ix) = (y.floor(), x.floor());
    let wy = cubic_weights(y - iy);
    let wx = cubic_weights(x - ix);
    let mut value = 0.0;
    for (row, &weight_y) in wy.iter().enumerate() {
        let row_index = (iy as isize + row as isize - 1).clamp(0, height as isize - 1) as usize;
        let mut row_value = 0.0;
        for (column, &weight_x) in wx.iter().enumerate() {
            let col_index =
                (ix as isize + column as isize - 1).clamp(0, width as isize - 1) as usize;
            row_value += weight_x * image[(row_index, col_index)].into();
        }
        value += weight_y * row_value;
    }
    value
}

fn error_function(x: f64) -> f64 {
    let magnitude = x.abs();
    if magnitude >= 6.0 {
        return 1.0_f64.copysign(x);
    }
    let square = magnitude * magnitude;
    let scaled_exp = magnitude * (-square).exp() / PI.sqrt();
    let erf = if magnitude <= 2.0 {
        // Regularized lower incomplete gamma P(1/2, x²), evaluated by its series.
        let (mut sum, mut term) = (2.0, 2.0);
        for n in 1..=64 {
            term *= square / (n as f64 + 0.5);
            sum += term;
            if term <= f64::EPSILON * sum {
                break;
            }
        }
        scaled_exp * sum
    } else {
        // Q(1/2, x²) from the continued fraction, evaluated with Lentz's method.
        let mut denominator = square + 0.5;
        let (mut c, mut d) = (1e300, 1.0 / denominator);
        let mut fraction = d;
        for n in 1..=64 {
            let n = n as f64;
            let numerator = -n * (n - 0.5);
            denominator += 2.0;
            c = denominator + numerator / c;
            d = 1.0 / (denominator + numerator * d);
            let change = c * d;
            fraction *= change;
            if (change - 1.0).abs() <= f64::EPSILON {
                break;
            }
        }
        1.0 - scaled_exp * fraction
    };
    erf.copysign(x)
}

struct EdgeFit {
    fitted_width: f64,
    lsf_width: f64,
    r2: f64,
}

fn fit_edge_spread(grid: &[f64], values: &[f64]) -> Option<EdgeFit> {
    let average = values.iter().sum::<f64>() / values.len() as f64;
    let centered: Vec<_> = values.iter().map(|&v| v - average).collect();
    let variation: f64 = centered.iter().map(|&v| v * v).sum();
    if variation <= 1e-12 {
        return None;
    }
    let mut model = vec![0.0; grid.len()];
    let mut error = |sigma| {
        for (v, &position) in model.iter_mut().zip(grid) {
            *v = error_function(position / (SQRT_2 * sigma));
        }
        let mean = model.iter().sum::<f64>() / model.len() as f64;
        let (covariance, norm) =
            model
                .iter_mut()
                .zip(&centered)
                .fold((0.0, 0.0), |(covariance, norm), (v, &sample)| {
                    *v -= mean;
                    (covariance + *v * sample, norm + *v * *v)
                });
        let amplitude = covariance / norm;
        if amplitude <= 0.0 {
            return variation;
        }
        centered
            .iter()
            .zip(&model)
            .map(|(&v, &m)| (v - amplitude * m).powi(2))
            .sum()
    };

    let (mut lo, mut hi) = (0.25, grid.last()? / 2.0);
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut left, mut right) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
    let (mut err_left, mut err_right) = (error(left), error(right));
    for _ in 0..24 {
        if err_left <= err_right {
            (hi, right, err_right) = (right, left, err_left);
            left = hi - ratio * (hi - lo);
            err_left = error(left);
        } else {
            (lo, left, err_left) = (left, right, err_right);
            right = lo + ratio * (hi - lo);
            err_right = error(right);
        }
    }
    let sigma = (lo + hi) / 2.0;
    let r2 = 1.0 - error(sigma) / variation;
    if r2 < 0.985 {
        return None;
    }
    let fitted_width = SIGMA_TO_FWHM * sigma;
    let lsf = smoothed_gradient(values, PROFILE_STEP);
    let peak = first_max(
        (0..grid.len()).filter(|&i| grid[i].abs() <= sigma.max(0.75)),
        &lsf,
    )?;
    let half = 0.5 * lsf[peak];
    let l = (0..peak).rfind(|&i| lsf[i] <= half)?;
    let r = (peak + 1..lsf.len()).find(|&i| lsf[i] <= half)?;
    if half <= 0.0 || l == 0 || r == grid.len() - 1 {
        return None;
    }
    let xl = linear_interp(half, (lsf[l], grid[l]), (lsf[l + 1], grid[l + 1]));
    let xr = linear_interp(half, (lsf[r], grid[r]), (lsf[r - 1], grid[r - 1]));
    let lsf_width = xr - xl;
    (0.65 * fitted_width..=1.45 * fitted_width)
        .contains(&lsf_width)
        .then_some(EdgeFit {
            fitted_width,
            lsf_width,
            r2,
        })
}

fn smoothed_gradient(values: &[f64], step: f64) -> Vec<f64> {
    let last = values.len() - 1;
    let gradient: Vec<_> = (0..=last)
        .map(|i| {
            let lo = i.saturating_sub(1);
            let hi = (i + 1).min(last);
            (values[hi] - values[lo]) / ((hi - lo) as f64 * step)
        })
        .collect();
    (0..=last)
        .map(|i| {
            0.25 * i.checked_sub(1).map_or(0.0, |j| gradient[j])
                + 0.5 * gradient[i]
                + 0.25 * gradient.get(i + 1).copied().unwrap_or(0.0)
        })
        .collect()
}

fn first_max(indices: impl Iterator<Item = usize>, values: &[f64]) -> Option<usize> {
    indices.reduce(|best, i| if values[i] > values[best] { i } else { best })
}

fn linear_interp(x: f64, (x0, y0): (f64, f64), (x1, y1): (f64, f64)) -> f64 {
    y0 + (x - x0) * ((y1 - y0) / (x1 - x0))
}

/// Average each coarse block in two f32 passes, including partial blocks along image borders.
fn coarse_luminance<T: Copy + Into<f64>>(image: ArrayView2<'_, T>, step: usize) -> Array2<f32> {
    let (height, width) = image.dim();
    Array2::from_shape_fn((height.div_ceil(step), width.div_ceil(step)), |(y, x)| {
        let y0 = y * step;
        let x0 = x * step;
        let y1 = (y0 + step).min(height);
        let x1 = (x0 + step).min(width);
        let sum = (y0..y1)
            .map(|y| (x0..x1).map(|x| image[(y, x)].into() as f32).sum::<f32>())
            .sum::<f32>();
        sum / ((y1 - y0) * (x1 - x0)) as f32
    })
}

struct EdgeCandidate {
    y: usize,
    x: usize,
    gy: f32,
    gx: f32,
    strength: f32,
}

struct EdgeSampler {
    half_len: f64,
    grid_radius: usize,
    probe_radius: usize,
    search_radius: usize,
    tail_count: usize,
    step: usize,
    height: usize,
    width: usize,
    sky: f64,
    span: f64,
    background: Vec<bool>,
}

impl EdgeSampler {
    fn new(half_len: f64, step: usize, coarse: &Array2<f32>, sky: f64, span: f64) -> Self {
        let (height, width) = coarse.dim();
        let dark_cutoff = sky + 0.15 * span;
        let mask: Vec<_> = coarse
            .iter()
            .map(|&v| f64::from(v) <= dark_cutoff)
            .collect();
        let grid_radius = (half_len / PROFILE_STEP) as usize;
        let search = (1.5 * step as f64).max(2.0);
        let probe_radius = ((half_len + search + 3.0) / PROFILE_STEP).ceil() as usize;
        Self {
            half_len,
            grid_radius,
            probe_radius,
            search_radius: (search / PROFILE_STEP) as usize,
            tail_count: ((2 * grid_radius + 1) / 7).max(5),
            step,
            height,
            width,
            sky,
            span,
            background: border_connected(&mask, height, width),
        }
    }

    fn candidates(&self, coarse: &Array2<f32>) -> Vec<EdgeCandidate> {
        let mut gradients = Vec::new();
        let mut max_strength = 0.0_f32;
        for y in 1..self.height - 1 {
            for x in 1..self.width - 1 {
                let gy = coarse[(y + 1, x)] - coarse[(y - 1, x)];
                let gx = coarse[(y, x + 1)] - coarse[(y, x - 1)];
                let strength = gy.hypot(gx);
                max_strength = max_strength.max(strength);
                gradients.push(EdgeCandidate {
                    y,
                    x,
                    gy,
                    gx,
                    strength,
                });
            }
        }
        let reach = (self.half_len / self.step as f64).max(1.0) as f32;
        gradients.retain(|edge| {
            if edge.strength <= 0.12 * max_strength {
                return false;
            }
            let y = (edge.y as f64 - f64::from(reach * edge.gy / edge.strength))
                .round_ties_even()
                .clamp(0.0, (self.height - 1) as f64) as usize;
            let x = (edge.x as f64 - f64::from(reach * edge.gx / edge.strength))
                .round_ties_even()
                .clamp(0.0, (self.width - 1) as f64) as usize;
            self.background[y * self.width + x]
        });
        gradients.sort_unstable_by(|a, b| {
            b.strength
                .total_cmp(&a.strength)
                .then_with(|| (b.y, b.x).cmp(&(a.y, a.x)))
        });
        gradients
    }

    fn point(&self, index: usize, radius: usize) -> f64 {
        (index as f64 - radius as f64) * PROFILE_STEP
    }

    fn profile<T: Copy + Into<f64>>(
        &self,
        image: ArrayView2<'_, T>,
        weight: Option<ArrayView2<'_, T>>,
        (ey, ex): (f64, f64),
        edge: EdgeCandidate,
    ) -> Option<Vec<f64>> {
        let ny = f64::from(edge.gy) / f64::from(edge.strength);
        let nx = f64::from(edge.gx) / f64::from(edge.strength);
        let position = |offset| (ey + offset * ny, ex + offset * nx);
        let (height, width) = image.dim();
        for offset in [-(self.probe_radius as f64), self.probe_radius as f64] {
            let (y, x) = position(offset * PROFILE_STEP);
            if y < 1.0 || y >= (height - 2) as f64 || x < 1.0 || x >= (width - 2) as f64 {
                return None;
            }
        }

        let samples: Vec<_> = (0..=2 * self.probe_radius)
            .map(|i| {
                let (y, x) = position(self.point(i, self.probe_radius));
                bicubic_sample_2d(image, y, x)
            })
            .collect();
        let gradient = smoothed_gradient(&samples, 1.0);
        let peak = first_max(
            self.probe_radius - self.search_radius..=self.probe_radius + self.search_radius,
            &gradient,
        )?;
        let profile = &samples[peak - self.grid_radius..=peak + self.grid_radius];
        let dark_tail = &profile[..self.tail_count];
        let light_tail = &profile[profile.len() - self.tail_count..];
        let dark = median(dark_tail);
        let contrast = median(light_tail) - dark;
        if contrast < 0.10 * self.span
            || dark > self.sky + 0.15 * self.span
            || stddev(dark_tail).max(stddev(light_tail)) > 0.12 * contrast
        {
            return None;
        }

        let normalized: Vec<_> = profile.iter().map(|&v| (v - dark) / contrast).collect();
        let crossing = normalized
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0] < 0.5 && pair[1] >= 0.5)
            .min_by_key(|(i, _)| i.abs_diff(self.grid_radius))?
            .0;
        let shift = linear_interp(
            0.5,
            (normalized[crossing], self.point(crossing, self.grid_radius)),
            (
                normalized[crossing + 1],
                self.point(crossing + 1, self.grid_radius),
            ),
        );
        if shift.abs() > 2.0 {
            return None;
        }

        let center = self.point(peak, self.probe_radius) + shift;
        let coordinates =
            (0..profile.len()).map(|i| position(center + self.point(i, self.grid_radius)));
        if !coordinates.clone().take(self.tail_count).any(|(y, x)| {
            let (y, x) = (y as usize / self.step, x as usize / self.step);
            self.background[y * self.width + x]
        }) {
            return None;
        }
        if let Some(weight) = weight {
            for (y, x) in coordinates.clone() {
                let (iy, ix) = (y.floor() as usize, x.floor() as usize);
                let footprint = weight.slice(s![iy - 1..=iy + 2, ix - 1..=ix + 2]);
                if !footprint.iter().all(|&v| v.into() > MIN_WEIGHT) {
                    return None;
                }
            }
        }
        Some(
            coordinates
                .map(|(y, x)| (bicubic_sample_2d(image, y, x) - dark) / contrast)
                .collect(),
        )
    }
}

fn measure_edge_normal_fwhm<T: Copy + Into<f64>>(
    luminance: ArrayView2<'_, T>,
    scale: f64,
    weight: Option<ArrayView2<'_, T>>,
) -> Option<(f64, String)> {
    let (height, width) = luminance.dim();
    let half_len = (7.0 * scale).max(8.0).min(height.min(width) as f64 / 6.0);
    if half_len < 5.0 {
        return None;
    }
    let step = height.max(width).div_ceil(1024);
    let coarse = coarse_luminance(luminance, step);
    if coarse.nrows().min(coarse.ncols()) < 3 {
        return None;
    }
    let levels: Vec<_> = coarse.iter().map(|&v| f64::from(v)).collect();
    if levels.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let sky = percentile(&levels, 0.10);
    let high = percentile(&levels, 0.995);
    let max_level = levels.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let span = (high - sky).max(0.1 * (max_level - sky));
    if span <= 1e-9 {
        return None;
    }

    let sampler = EdgeSampler::new(half_len, step, &coarse, sky, span);
    if !sampler.background.contains(&true) {
        return None;
    }
    let mut occupied = HashSet::new();
    let mut profiles = Vec::new();
    let spacing = (3.0 * scale).max(2.0 * step as f64);
    let coarse_offset = (step - 1) as f64 / 2.0;
    for edge in sampler.candidates(&coarse).into_iter().take(2000) {
        let ey = (edge.y * step) as f64 + coarse_offset;
        let ex = (edge.x * step) as f64 + coarse_offset;
        let cell = ((ey / spacing) as usize, (ex / spacing) as usize);
        if !occupied.contains(&cell)
            && let Some(profile) = sampler.profile(luminance, weight, (ey, ex), edge)
        {
            profiles.push(profile);
            occupied.insert(cell);
            if profiles.len() >= 64 {
                break;
            }
        }
    }
    if profiles.len() < 12 {
        return None;
    }

    let indices = 0..=2 * sampler.grid_radius;
    let grid: Vec<_> = indices
        .clone()
        .map(|i| sampler.point(i, sampler.grid_radius))
        .collect();
    let median_profile: Vec<_> = indices
        .map(|i| {
            median(
                &profiles
                    .iter()
                    .map(|profile| profile[i])
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let fit = fit_edge_spread(&grid, &median_profile)?;
    Some((
        fit.fitted_width,
        format!(
            "外缘 ESF 拟合 ({} 条法线，双侧 LSF {:.2} px，R²={:.4})",
            profiles.len(),
            fit.lsf_width,
            fit.r2
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array3, array};

    const GAUSSIAN: FwhmOptions = FwhmOptions {
        scale: 2.0,
        kernel: FwhmKernel::Gaussian,
        param: 0.70,
        prefer_limb: false,
    };
    const SQUARE: FwhmOptions = FwhmOptions {
        scale: 2.0,
        kernel: FwhmKernel::Square,
        param: 0.50,
        prefer_limb: false,
    };

    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} vs {expected} (±{tolerance})"
        );
    }

    fn blurred_limb(sigma: f64) -> Array2<f64> {
        Array2::from_shape_fn((160, 192), |(y, x)| {
            let distance = 55.0 - (x as f64 - 96.4).hypot(y as f64 - 79.2);
            0.03 + 0.36 * (1.0 + error_function(distance / (SQRT_2 * sigma)))
        })
    }

    fn point_source(y: f64, x: f64) -> f64 {
        let xx = x - 57.26;
        let yy = y - 50.64;
        let u = 0.8 * xx + 0.6 * yy;
        let v = -0.6 * xx + 0.8 * yy;
        0.13 + 0.71 * (-0.5 * ((u / 2.2).powi(2) + (v / 1.65).powi(2))).exp()
    }

    #[test]
    fn matches_reference_error_function_at_representative_arguments() {
        for (argument, expected) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (-1.0, -0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (2.25, 0.998_537_283_413_318_8),
            (-4.0, -0.999_999_984_582_742_1),
        ] {
            assert_near(error_function(argument), expected, 3e-15);
        }
    }

    #[test]
    fn lunar_esf_recovers_two_distinct_widths() {
        for (sigma, python_width) in [(1.8, 4.244_712_219_712_34), (2.7, 6.360_006_222_919_194)] {
            let estimate =
                measure_empirical_fwhm(blurred_limb(sigma).view().into_dyn(), None, GAUSSIAN)
                    .expect("PSF estimate");
            assert_eq!(estimate.method, FwhmMethod::EdgeEsf);
            assert!(estimate.detail.contains("LSF"));
            assert_near(estimate.width_px, sigma * SIGMA_TO_FWHM, 0.25);
            assert_near(estimate.width_px, python_width, 0.05);
        }
    }

    #[test]
    fn limb_below_sampling_floor_uses_theoretical_width() {
        let estimate = measure_empirical_fwhm(blurred_limb(0.8).view().into_dyn(), None, GAUSSIAN)
            .expect("PSF estimate");
        assert_eq!(estimate.method, FwhmMethod::Theoretical);
        assert_near(estimate.width_px, 3.566_081_921_755_742_5, 1e-12);
        assert_eq!(estimate.width_px, estimate.floor_px);
        assert!(estimate.detail.contains("低于下限"));
    }

    #[test]
    fn rgb_limb_and_coverage_use_green_channel() {
        let limb = blurred_limb(2.7);
        let rgb = Array3::from_shape_fn((160, 192, 3), |(y, x, channel)| {
            if channel == 1 {
                limb[(y, x)] as f32
            } else {
                0.2
            }
        });
        let weight = Array3::from_shape_fn(rgb.dim(), |(y, x, channel)| {
            if channel == 1 && limb[(y, x)] <= 0.4 {
                0.0_f32
            } else {
                1.0
            }
        });
        let options = FwhmOptions {
            prefer_limb: true,
            ..GAUSSIAN
        };
        let unmasked =
            measure_empirical_fwhm(rgb.view().into_dyn(), None, options).expect("RGB estimate");
        assert_eq!(unmasked.method, FwhmMethod::EdgeEsf);
        assert_near(unmasked.width_px, 6.360_006_222_919_194, 0.05);
        for mask in [
            weight.view().into_dyn(),
            weight.index_axis(Axis(2), 1).into_dyn(),
        ] {
            let masked = measure_empirical_fwhm(rgb.view().into_dyn(), Some(mask), options)
                .expect("masked RGB estimate");
            assert_eq!(masked.method, FwhmMethod::Theoretical);
        }
    }

    #[test]
    fn lunar_esf_rejects_internal_shadow() {
        let step = |distance, sigma| 0.5 * (1.0 + error_function(distance / (SQRT_2 * sigma)));
        let clear = Array2::from_shape_fn((512, 512), |(y, x)| {
            let radius = (x as f64 - 256.0).hypot(y as f64 - 256.0);
            0.03 + step(176.0 - radius, 1.3) * (0.24 + 0.62 * step(140.0 - radius, 8.0))
        });
        let shaded = Array2::from_shape_fn(clear.dim(), |(y, x)| {
            let radius = (x as f64 - 256.0).hypot(y as f64 - 256.0);
            let shadow = step(radius - 72.0, 3.0) * step(112.0 - radius, 3.0);
            0.03 + (clear[(y, x)] - 0.03) * (1.0 - shadow)
        });
        let options = FwhmOptions {
            prefer_limb: true,
            param: 0.5,
            ..GAUSSIAN
        };
        let clear =
            measure_empirical_fwhm(clear.view().into_dyn(), None, options).expect("clear limb");
        let shaded =
            measure_empirical_fwhm(shaded.view().into_dyn(), None, options).expect("shaded limb");
        assert_eq!(clear.method, FwhmMethod::EdgeEsf);
        assert_eq!(shaded.method, FwhmMethod::EdgeEsf);
        assert_near(clear.width_px, shaded.width_px, 0.15);
    }

    #[test]
    fn fits_a_rotated_subpixel_point_source_in_rgb_mean() {
        let mono = Array2::from_shape_fn((112, 120), |(y, x)| point_source(y as f64, x as f64));
        let rgb = Array3::from_shape_fn((112, 120, 3), |(y, x, channel)| {
            if channel == 1 { 0.13 } else { mono[(y, x)] }
        });
        for image in [mono.view().into_dyn(), rgb.view().into_dyn()] {
            let estimate =
                measure_empirical_fwhm(image, None, SQUARE).expect("point-source estimate");
            assert_eq!(estimate.method, FwhmMethod::PointSource);
            assert_near(estimate.width_px, 4.486_534_756_685_883_5, 1e-9);
            assert!(estimate.detail.contains("x=57, y=51, 5.18×3.89 px"));
        }
    }

    #[test]
    fn summarizes_multiple_qualified_sources() {
        let image = Array2::from_shape_fn((112, 120), |(y, x)| {
            let point = |dy: f64, dx: f64| point_source(y as f64 - dy, x as f64 - dx) - 0.13;
            0.13 + point(0.0, 0.0) + 0.6 * point(30.0, -23.0) + 0.2 * point(-24.0, -26.0)
        });
        let estimate = measure_empirical_fwhm(image.view().into_dyn(), None, SQUARE)
            .expect("multiple point-source estimate");
        assert_eq!(estimate.method, FwhmMethod::PointSource);
        assert_near(estimate.width_px, 4.486_534_756_685_883_5, 1e-9);
        assert!(estimate.detail.contains("2 颗星/卫星"));
    }

    #[test]
    fn large_field_point_source_reports_full_image_coordinates() {
        let image = Array2::from_shape_fn((1100, 1900), |(y, x)| {
            point_source(y as f64 - 820.0, x as f64 - 1600.0) as f32
        });
        let estimate = measure_empirical_fwhm(image.view().into_dyn(), None, SQUARE)
            .expect("large-field point-source estimate");
        assert_eq!(estimate.method, FwhmMethod::PointSource);
        assert_near(estimate.width_px, 4.486_534_756_685_883_5, 1e-6);
        assert!(estimate.detail.contains("x=1657, y=871"));
    }

    #[test]
    fn large_lunar_field_uses_coarse_candidates_at_native_resolution() {
        let image = Array2::from_shape_fn((256, 1101), |(y, x)| {
            let distance = 80.0 - (x as f64 - 865.4).hypot(y as f64 - 128.2);
            (0.03 + 0.36 * (1.0 + error_function(distance / (SQRT_2 * 2.7)))) as f32
        });
        let options = FwhmOptions {
            prefer_limb: true,
            ..GAUSSIAN
        };
        let estimate = measure_empirical_fwhm(image.view().into_dyn(), None, options)
            .expect("large-field limb estimate");
        assert_eq!(estimate.method, FwhmMethod::EdgeEsf);
        assert_near(estimate.width_px, 2.7 * SIGMA_TO_FWHM, 0.25);
    }

    #[test]
    fn bicubic_sampling_reproduces_grid_points_and_linear_plane() {
        let plane = Array2::from_shape_fn((8, 9), |(y, x)| 2.0 * y as f64 - 3.0 * x as f64 + 7.0);
        assert_eq!(bicubic_sample_2d(plane.view(), 0.0, 8.0), plane[(0, 8)]);
        assert_near(bicubic_sample_2d(plane.view(), 3.2, 4.6), -0.4, 1e-12);
    }

    #[test]
    fn invalid_options_and_weight_dimensions_return_errors() {
        let mono = array![[0.2, 0.3], [0.4, 0.5]];
        let wrong = array![[0.1]];
        let image = mono.view().into_dyn();
        let estimate = measure_empirical_fwhm(image.clone(), None, SQUARE).expect("small image");
        assert_eq!(estimate.method, FwhmMethod::Theoretical);
        assert!(
            measure_empirical_fwhm(image.clone(), Some(wrong.view().into_dyn()), SQUARE).is_err()
        );
        assert!(
            measure_empirical_fwhm(
                image,
                None,
                FwhmOptions {
                    scale: f64::NAN,
                    ..SQUARE
                }
            )
            .is_err()
        );
    }
}
