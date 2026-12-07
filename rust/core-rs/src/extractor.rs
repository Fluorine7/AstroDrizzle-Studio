use std::ops::Range;
use std::sync::Arc;

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::bayer::bayer_channel_slices;
use crate::numeric::{linspace_indices, median, pairwise_sum, phase_correlation_2d};
use crate::{
    BayerPattern, CoreError, CoreResult, ExtractedDataset, FrameSequence, MonoStack, RawImage,
    SequenceKind, TargetMode, Tensor3, Tensor4,
};

pub type ProgressCallback = dyn Fn(u8, &str) + Send + Sync;
pub type CancelFlag = dyn Fn() -> bool + Send + Sync;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimestampRegion {
    pub rows: Range<usize>,
    pub cols: Range<usize>,
}

#[derive(Debug, Clone)]
struct PlanetGuide {
    rows: Range<usize>,
    cols: Range<usize>,
    peak_y: usize,
    peak_x: usize,
    reference: Array2<f32>,
    peak_signal: f32,
}

pub fn dilate_mask(mask: &[bool], height: usize, width: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || !mask.iter().any(|value| *value) {
        return mask.to_vec();
    }
    let mut row_dilated = vec![false; height * (width + 2 * radius)];
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] {
                for offset in 0..=2 * radius {
                    row_dilated[y * (width + 2 * radius) + x + offset] = true;
                }
            }
        }
    }
    let mut output = vec![false; height * width];
    for y in 0..height {
        for x in 0..width {
            let mut active = false;
            for offset in 0..=2 * radius {
                if row_dilated[y * (width + 2 * radius) + x + offset] {
                    active = true;
                    break;
                }
            }
            output[y * width + x] = active;
        }
    }
    output
}

/// Locate opaque timestamp strips with bright glyphs at a horizontal sensor edge.
pub fn find_timestamp_regions(image: ArrayView2<'_, f64>, raw_max: f64) -> Vec<TimestampRegion> {
    let height = image.nrows();
    let width = image.ncols();
    let depth = 96.min(height / 6);
    let mut regions = Vec::new();
    if depth < 12 {
        return regions;
    }

    for bottom in [false, true] {
        let mut black = vec![false; depth * width];
        for dy in 0..depth {
            let y = if bottom { height - 1 - dy } else { dy };
            for x in 0..width {
                black[dy * width + x] = image[(y, x)] <= 0.002 * raw_max;
            }
        }
        let mut edge_columns = vec![false; width];
        for x in 0..width {
            let count = (0..4).filter(|dy| black[*dy * width + x]).count();
            edge_columns[x] = count >= 3;
        }
        let runs = bool_runs(&edge_columns);
        for (x0, x1) in runs {
            if x1 - x0 < 32 {
                continue;
            }
            let row_black_fraction = |dy: usize| {
                let count = (x0..x1).filter(|x| black[dy * width + *x]).count();
                count as f64 / (x1 - x0) as f64
            };
            let sky = (0..depth)
                .map(|dy| row_black_fraction(dy) < 0.25)
                .collect::<Vec<_>>();
            let mut strip_height = None;
            for dy in 0..sky.len().saturating_sub(2) {
                if sky[dy] && sky[dy + 1] && sky[dy + 2] {
                    strip_height = Some(dy);
                    break;
                }
            }
            let Some(strip_height) = strip_height else {
                continue;
            };
            if strip_height < 8 || x1 - x0 < 4 * strip_height {
                continue;
            }

            let mut glyph_columns = vec![false; x1 - x0];
            let mut glyph_rows = 0;
            for dy in 0..strip_height {
                let mut row_has_glyph = false;
                for x in x0..x1 {
                    let glyph =
                        image[(if bottom { height - 1 - dy } else { dy }, x)] > 0.55 * raw_max;
                    glyph_columns[x - x0] |= glyph;
                    row_has_glyph |= glyph;
                }
                glyph_rows += usize::from(row_has_glyph);
            }
            let glyph_runs = bool_runs(&glyph_columns);
            if glyph_runs.len() < 4 || glyph_rows < 5 {
                continue;
            }
            let rows = if bottom {
                height - strip_height..height
            } else {
                0..strip_height
            };
            regions.push(TimestampRegion { rows, cols: x0..x1 });
        }
    }
    regions
}

fn bool_runs(values: &[bool]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for (index, value) in values.iter().copied().enumerate() {
        match (start, value) {
            (None, true) => start = Some(index),
            (Some(begin), false) => {
                runs.push((begin, index));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(begin) = start {
        runs.push((begin, values.len()));
    }
    runs
}

pub fn brightest_binned_pixel(
    image: ArrayView2<'_, f64>,
    excluded: &[TimestampRegion],
    y_offset: usize,
    x_offset: usize,
) -> CoreResult<(usize, usize)> {
    let height = image.nrows() / 2;
    let width = image.ncols() / 2;
    if height == 0 || width == 0 {
        return Err(CoreError::invalid_data(
            "cannot locate a target in an empty image",
        ));
    }
    let mut binned = Array2::<f64>::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            binned[(y, x)] = image[(2 * y, 2 * x)]
                + image[(2 * y, 2 * x + 1)]
                + image[(2 * y + 1, 2 * x)]
                + image[(2 * y + 1, 2 * x + 1)];
        }
    }
    let image_height = 2 * height;
    let image_width = 2 * width;
    for region in excluded {
        let top = region.rows.start.saturating_sub(y_offset).min(image_height);
        let bottom = region.rows.end.saturating_sub(y_offset).min(image_height);
        let left = region.cols.start.saturating_sub(x_offset).min(image_width);
        let right = region.cols.end.saturating_sub(x_offset).min(image_width);
        if bottom > top && right > left {
            for y in top / 2..bottom.div_ceil(2) {
                for x in left / 2..right.div_ceil(2) {
                    binned[(y, x)] = f64::NEG_INFINITY;
                }
            }
        }
    }
    let mut best = (0, 0);
    let mut best_value = f64::NEG_INFINITY;
    for ((y, x), value) in binned.indexed_iter() {
        if *value > best_value {
            best_value = *value;
            best = (y, x);
        }
    }
    Ok((y_offset + 2 * best.0, x_offset + 2 * best.1))
}

fn bin_planet_signal(
    image: ArrayView2<'_, f64>,
    excluded: &[TimestampRegion],
    y_offset: usize,
    x_offset: usize,
) -> Array2<f32> {
    let height = image.nrows() / 4;
    let width = image.ncols() / 4;
    let mut binned = Array2::<f32>::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for dy in 0..4 {
                for dx in 0..4 {
                    sum += image[(4 * y + dy, 4 * x + dx)];
                }
            }
            binned[(y, x)] = (sum / 16.0) as f32;
        }
    }
    let values = binned.iter().copied().map(f64::from).collect::<Vec<_>>();
    let center = median(&values) as f32;
    binned.mapv_inplace(|value| value - center);
    for region in excluded {
        let top = region.rows.start.saturating_sub(y_offset).min(4 * height);
        let bottom = region.rows.end.saturating_sub(y_offset).min(4 * height);
        let left = region.cols.start.saturating_sub(x_offset).min(4 * width);
        let right = region.cols.end.saturating_sub(x_offset).min(4 * width);
        if bottom > top && right > left {
            for y in top / 4..bottom.div_ceil(4) {
                for x in left / 4..right.div_ceil(4) {
                    binned[(y, x)] = 0.0;
                }
            }
        }
    }
    binned
}

fn planet_tracking_guide(
    samples: &[Array2<f32>],
    raw_max: f64,
    radius: usize,
) -> Option<PlanetGuide> {
    if samples.is_empty() {
        return None;
    }
    let (height, width) = samples[0].dim();
    let midpoint = (samples.len() - 1) / 2;
    let mut persistent = Array2::<f32>::zeros((height, width));
    let mut values = Vec::with_capacity(samples.len());
    for y in 0..height {
        for x in 0..width {
            values.clear();
            values.extend(samples.iter().map(|sample| f64::from(sample[(y, x)])));
            values.sort_unstable_by(f64::total_cmp);
            persistent[(y, x)] = values[midpoint] as f32;
        }
    }
    let mut smoothed = Array2::<f32>::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for dy in 0..3 {
                let yy = (y as isize + dy as isize - 1).clamp(0, height as isize - 1) as usize;
                for dx in 0..3 {
                    let xx = (x as isize + dx as isize - 1).clamp(0, width as isize - 1) as usize;
                    sum += persistent[(yy, xx)];
                }
            }
            smoothed[(y, x)] = sum / 9.0;
        }
    }
    let mut peak = (0, 0);
    let mut signal = f32::NEG_INFINITY;
    for ((y, x), value) in smoothed.indexed_iter() {
        if *value > signal {
            signal = *value;
            peak = (y, x);
        }
    }
    let mut sparse = Vec::new();
    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(2) {
            sparse.push(f64::from(persistent[(y, x)]));
        }
    }
    let noise = median(&sparse.iter().map(|value| value.abs()).collect::<Vec<_>>());
    let threshold = (6.0 * noise).max(0.004 * raw_max);
    if std::env::var_os("ASTRO_DRIZZLE_DEBUG_EXTRACT").is_some() {
        eprintln!(
            "planet_guide signal={signal} noise={noise} threshold={threshold} peak={} {}",
            peak.0, peak.1
        );
    }
    if f64::from(signal) < threshold {
        return None;
    }
    let left = peak.1.saturating_sub(radius);
    let right = (peak.1 + radius + 1).min(width);
    let top = peak.0.saturating_sub(radius);
    let bottom = (peak.0 + radius + 1).min(height);
    let minimum_peak = samples
        .iter()
        .map(|sample| {
            let mut value = f32::NEG_INFINITY;
            for y in top..bottom {
                for x in left..right {
                    value = value.max(sample[(y, x)]);
                }
            }
            value
        })
        .fold(f32::INFINITY, f32::min);
    if std::env::var_os("ASTRO_DRIZZLE_DEBUG_EXTRACT").is_some() {
        eprintln!(
            "planet_guide window x={left}..{right} y={top}..{bottom} min_peak={minimum_peak} signal={signal}"
        );
    }
    if minimum_peak < 0.35 * signal {
        return None;
    }
    let template = persistent
        .slice(ndarray::s![top..bottom, left..right])
        .to_owned();
    let peak_signal = template.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let reference = template.mapv(|value| (value - 0.08 * peak_signal).max(0.0).sqrt());
    Some(PlanetGuide {
        rows: 4 * top..4 * bottom,
        cols: 4 * left..4 * right,
        peak_y: 4 * peak.0 + 2,
        peak_x: 4 * peak.1 + 2,
        reference,
        peak_signal,
    })
}

fn locate_planet(
    signal: ArrayView2<'_, f64>,
    y_offset: usize,
    guide: &PlanetGuide,
    excluded: &[TimestampRegion],
) -> CoreResult<(usize, usize)> {
    let patch = signal.slice(ndarray::s![
        guide.rows.start - y_offset..guide.rows.end - y_offset,
        guide.cols.clone()
    ]);
    let mut current = bin_planet_signal(patch, excluded, guide.rows.start, guide.cols.start);
    current.mapv_inplace(|value| {
        (value.min(1.6 * guide.peak_signal) - 0.08 * guide.peak_signal)
            .max(0.0)
            .sqrt()
    });
    let reference_f64 = guide.reference.mapv(f64::from);
    let current_f64 = current.mapv(f64::from);
    let (dx, dy) = phase_correlation_2d(reference_f64.view(), current_f64.view())?;
    let mut py = guide.peak_y;
    let mut px = guide.peak_x;
    if dx.hypot(dy) < current.nrows().min(current.ncols()) as f64 / 3.0 {
        py = (py as isize + 2 * (2.0 * dy).round() as isize) as usize;
        px = (px as isize + 2 * (2.0 * dx).round() as isize) as usize;
    }
    py = py.clamp(guide.rows.start, guide.rows.end - 2);
    px = px.clamp(guide.cols.start, guide.cols.end - 2);
    let y0 = guide.rows.start.max(py.saturating_sub(10));
    let y1 = guide.rows.end.min(py + 12);
    let x0 = guide.cols.start.max(px.saturating_sub(10));
    let x1 = guide.cols.end.min(px + 12);
    brightest_binned_pixel(
        signal.slice(ndarray::s![y0 - y_offset..y1 - y_offset, x0..x1]),
        excluded,
        y0,
        x0,
    )
}

fn planet_intruder_mask(crop: ArrayView2<'_, f64>, peak: f64) -> Option<Vec<bool>> {
    let height = crop.nrows();
    let width = crop.ncols();
    let mut bright = vec![false; (height / 2) * (width / 2)];
    let mut any = false;
    for y in 0..height / 2 {
        for x in 0..width / 2 {
            let value = crop[(2 * y, 2 * x)]
                + crop[(2 * y, 2 * x + 1)]
                + crop[(2 * y + 1, 2 * x)]
                + crop[(2 * y + 1, 2 * x + 1)];
            if value > 8.0 * peak {
                bright[y * (width / 2) + x] = true;
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    let dilated = dilate_mask(&bright, height / 2, width / 2, 7);
    let mut output = vec![false; height * width];
    for y in 0..height {
        for x in 0..width {
            output[y * width + x] = dilated[(y / 2) * (width / 2) + x / 2];
        }
    }
    Some(output)
}

fn transit_center(
    signal: ArrayView2<'_, f64>,
    x: usize,
    y: usize,
    crop_w: usize,
    crop_h: usize,
) -> (f64, f64) {
    let radius_x = crop_w.min(256);
    let radius_y = crop_h.min(256);
    let x0 = x.saturating_sub(radius_x);
    let x1 = (x + radius_x + 1).min(signal.ncols());
    let y0 = y.saturating_sub(radius_y);
    let y1 = (y + radius_y + 1).min(signal.nrows());
    let peak = signal
        .slice(ndarray::s![y0..y1, x0..x1])
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for yy in y0..y1 {
        for xx in x0..x1 {
            let value = (signal[(yy, xx)] - 0.10 * peak).max(0.0).sqrt();
            total += value;
            sum_x += value * xx as f64;
            sum_y += value * yy as f64;
        }
    }
    if total <= 0.0 {
        (x as f64, y as f64)
    } else {
        (sum_x / total, sum_y / total)
    }
}

fn outer_sky_mask(
    height: usize,
    width: usize,
    static_mask: Option<ArrayView2<'_, u8>>,
) -> Vec<bool> {
    let margin_y = 12.min(height / 6);
    let margin_x = 12.min(width / 6);
    let mut border = vec![false; height * width];
    for y in 0..height {
        for x in 0..width {
            border[y * width + x] =
                y < margin_y || y + margin_y >= height || x < margin_x || x + margin_x >= width;
        }
    }
    if let Some(static_mask) = static_mask {
        let mut valid = border
            .iter()
            .copied()
            .zip(static_mask.iter().copied())
            .map(|(border, mask)| border && mask != 0)
            .collect::<Vec<_>>();
        if valid.iter().filter(|value| **value).count() >= 40 {
            return valid;
        }
        valid.clear();
    }
    border
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments are fixed geometric and photometric inputs from extraction"
)]
fn compute_sharpness_and_bg(
    crop: ArrayView2<'_, f64>,
    local_center_y: usize,
    local_center_x: usize,
    is_color: bool,
    bayer_pattern: BayerPattern,
    static_mask: Option<ArrayView2<'_, u8>>,
    raw_max: f64,
    mode: TargetMode,
) -> CoreResult<(f64, f64, f64, Vec<f64>)> {
    let height = crop.nrows();
    let width = crop.ncols();
    let (background, signal, by0, bx0, signal_height, signal_width) = if mode == TargetMode::Lunar {
        let mut box_height = 640.min((((height * 7) / 10) / 2) * 2).max(16);
        let mut box_width = 640.min((((width * 7) / 10) / 2) * 2).max(16);
        box_height = box_height.min(height);
        box_width = box_width.min(width);
        let top = (((height - box_height) / 4) * 2).min(height - box_height);
        let left = (((width - box_width) / 4) * 2).min(width - box_width);
        let mut signal = Array2::<f64>::zeros((box_height, box_width));
        for y in 0..box_height {
            for x in 0..box_width {
                signal[(y, x)] = crop[(top + y, left + x)].max(0.0);
            }
        }
        (
            vec![0.0; if is_color { 4 } else { 1 }],
            signal,
            top,
            left,
            box_height,
            box_width,
        )
    } else {
        let border = outer_sky_mask(height, width, static_mask);
        let background = if is_color {
            let slices = bayer_channel_slices(bayer_pattern);
            let sites = [slices.red, slices.green1, slices.green2, slices.blue];
            sites
                .into_iter()
                .map(|(dy, dx)| {
                    let mut values = Vec::new();
                    let mut all = Vec::new();
                    for y in (dy..height).step_by(2) {
                        for x in (dx..width).step_by(2) {
                            all.push(crop[(y, x)]);
                            if border[y * width + x] {
                                values.push(crop[(y, x)]);
                            }
                        }
                    }
                    if values.is_empty() {
                        median(&all)
                    } else {
                        median(&values)
                    }
                })
                .collect::<Vec<_>>()
        } else {
            let values = border
                .iter()
                .enumerate()
                .filter(|(_, valid)| **valid)
                .map(|(index, _)| crop[(index / width, index % width)])
                .collect::<Vec<_>>();
            let all = crop.iter().copied().collect::<Vec<_>>();
            vec![if values.is_empty() {
                median(&all)
            } else {
                median(&values)
            }]
        };
        let mean_background = background.iter().sum::<f64>() / background.len() as f64;
        let half_y = (28.min(height / 2 - 4) / 2 * 2).max(8);
        let half_x = (28.min(width / 2 - 4) / 2 * 2).max(8);
        let top = (((local_center_y.saturating_sub(half_y)) / 2) * 2)
            .min(height.saturating_sub(2 * half_y));
        let left = (((local_center_x.saturating_sub(half_x)) / 2) * 2)
            .min(width.saturating_sub(2 * half_x));
        let box_height = (2 * half_y).min(height - top);
        let box_width = (2 * half_x).min(width - left);
        let mut signal = Array2::<f64>::zeros((box_height, box_width));
        for y in 0..box_height {
            for x in 0..box_width {
                let value = (crop[(top + y, left + x)] - mean_background).max(0.0);
                let valid = static_mask
                    .map(|mask| mask[(top + y, left + x)] != 0)
                    .unwrap_or(true);
                signal[(y, x)] = if valid { value } else { 0.0 };
            }
        }
        (background, signal, top, left, box_height, box_width)
    };

    let _ = (by0, bx0, signal_height, signal_width);
    let (gradient_energy, laplacian_energy, normalization) = if is_color {
        let slices = bayer_channel_slices(bayer_pattern);
        let green1 = extract_sublattice(signal.view(), slices.green1);
        let green2 = extract_sublattice(signal.view(), slices.green2);
        let height = green1.nrows().min(green2.nrows());
        let width = green1.ncols().min(green2.ncols());
        let first_green_at_top_right = slices.green1 == (0, 1);
        let mut gradient = 0.0;
        let mut green_sum = 0.0;
        let mut laplacian = 0.0;
        for y in 0..height {
            for x in 0..width {
                let g1 = green1[(y, x)];
                let g2 = green2[(y, x)];
                let difference = g1 - g2;
                gradient += difference * difference;
                green_sum += g1 + g2;
            }
        }
        for y in 0..height {
            for x in 0..width.saturating_sub(1) {
                let difference = if first_green_at_top_right {
                    green1[(y, x)] - green2[(y, x + 1)]
                } else {
                    green1[(y, x + 1)] - green2[(y, x)]
                };
                gradient += difference * difference;
            }
        }
        for y in 0..height.saturating_sub(1) {
            for x in 0..width {
                gradient += (green1[(y + 1, x)] - green2[(y, x)]).powi(2);
            }
        }
        for y in 0..height.saturating_sub(1) {
            for x in 0..width.saturating_sub(1) {
                let difference = if first_green_at_top_right {
                    green1[(y + 1, x)] - green2[(y, x + 1)]
                } else {
                    green1[(y + 1, x + 1)] - green2[(y, x)]
                };
                gradient += difference * difference;
            }
        }
        for y in 0..height.saturating_sub(1) {
            for x in 0..width.saturating_sub(1) {
                let (center, neighbors) = if first_green_at_top_right {
                    (
                        green2[(y, x + 1)],
                        green1[(y, x + 1)]
                            + green1[(y, x)]
                            + green1[(y + 1, x + 1)]
                            + green1[(y + 1, x)],
                    )
                } else {
                    (
                        green2[(y, x)],
                        green1[(y, x)]
                            + green1[(y, x + 1)]
                            + green1[(y + 1, x)]
                            + green1[(y + 1, x + 1)],
                    )
                };
                laplacian += (4.0 * center - neighbors).powi(2);
            }
        }
        (gradient, laplacian, green_sum.max(1e-6 * raw_max))
    } else {
        let mut gradient = 0.0;
        for y in 1..signal.nrows().saturating_sub(1) {
            for x in 1..signal.ncols().saturating_sub(1) {
                let gx = signal[(y, x + 1)] - signal[(y, x - 1)];
                let gy = signal[(y + 1, x)] - signal[(y - 1, x)];
                gradient += gx * gx + gy * gy;
            }
        }
        let mut laplacian = 0.0;
        let mut sum = 0.0;
        for y in 0..signal.nrows() {
            for x in 0..signal.ncols() {
                sum += signal[(y, x)];
                if y > 0 && x > 0 && y + 1 < signal.nrows() && x + 1 < signal.ncols() {
                    let value = 4.0 * signal[(y, x)]
                        - signal[(y - 1, x)]
                        - signal[(y + 1, x)]
                        - signal[(y, x - 1)]
                        - signal[(y, x + 1)];
                    laplacian += value * value;
                }
            }
        }
        (gradient, laplacian, sum.max(1e-6 * raw_max))
    };
    Ok((
        gradient_energy.sqrt(),
        gradient_energy.sqrt() / normalization * 1000.0,
        laplacian_energy.sqrt() / normalization * 1000.0,
        background,
    ))
}

fn extract_sublattice(image: ArrayView2<'_, f64>, (dy, dx): (usize, usize)) -> Array2<f64> {
    let height = image.nrows().saturating_sub(dy).div_ceil(2);
    let width = image.ncols().saturating_sub(dx).div_ceil(2);
    let mut output = Array2::<f64>::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            output[(y, x)] = image[(dy + 2 * y, dx + 2 * x)];
        }
    }
    output
}

fn round_half_to_even(value: f64) -> i64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 {
        floor as i64
    } else if fraction > 0.5 {
        floor as i64 + 1
    } else if floor as i64 % 2 == 0 {
        floor as i64
    } else {
        floor as i64 + 1
    }
}

pub fn raw_plane_f64(image: &RawImage, channel: Option<usize>) -> CoreResult<Array2<f64>> {
    let height = image.height();
    let width = image.width();
    let mut output = Array2::<f64>::zeros((height, width));
    match image {
        RawImage::Mono8 { data, .. } => {
            for (target, value) in output.iter_mut().zip(data) {
                *target = f64::from(*value);
            }
        }
        RawImage::Mono16 { data, .. } => {
            for (target, value) in output.iter_mut().zip(data) {
                *target = f64::from(*value);
            }
        }
        RawImage::MonoF32 { data, .. } => {
            for (target, value) in output.iter_mut().zip(data) {
                *target = f64::from(*value);
            }
        }
        RawImage::MonoF64 { data, .. } => {
            output.assign(
                &Array2::from_shape_vec((height, width), data.clone())
                    .map_err(|error| CoreError::invalid_data(error.to_string()))?,
            );
        }
        RawImage::Rgb8 { data, .. } => {
            let channel = channel.unwrap_or(1);
            for y in 0..height {
                for x in 0..width {
                    output[(y, x)] = f64::from(data[(y * width + x) * 3 + channel]);
                }
            }
        }
        RawImage::Rgb16 { data, .. } => {
            let channel = channel.unwrap_or(1);
            for y in 0..height {
                for x in 0..width {
                    output[(y, x)] = f64::from(data[(y * width + x) * 3 + channel]);
                }
            }
        }
    }
    Ok(output)
}

#[derive(Clone)]
pub struct ExtractOptions {
    pub mode: TargetMode,
    pub is_color: bool,
    pub bayer_pattern: BayerPattern,
    pub crop_size: i32,
    pub progress_cb: Option<Arc<ProgressCallback>>,
    pub cancel_flag: Option<Arc<CancelFlag>>,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            mode: TargetMode::Planet,
            is_color: true,
            bayer_pattern: BayerPattern::Rggb,
            crop_size: -2,
            progress_cb: None,
            cancel_flag: None,
        }
    }
}

enum CropPixels {
    Mono(Vec<f32>),
    Rgb([Vec<f32>; 3]),
}

impl CropPixels {
    fn from_image(
        image: &RawImage,
        rgb_input: bool,
        top: usize,
        left: usize,
        height: usize,
        width: usize,
    ) -> CoreResult<Self> {
        if top + height > image.height() || left + width > image.width() {
            return Err(CoreError::invalid_data(format!(
                "crop {}x{} at ({left},{top}) exceeds image {}x{}",
                width,
                height,
                image.width(),
                image.height()
            )));
        }
        if rgb_input {
            let mut channels = [
                Vec::with_capacity(height * width),
                Vec::with_capacity(height * width),
                Vec::with_capacity(height * width),
            ];
            for y in top..top + height {
                for x in left..left + width {
                    for (channel, plane) in channels.iter_mut().enumerate() {
                        plane.push(sample_raw_image(image, y, x, Some(channel))? as f32);
                    }
                }
            }
            Ok(Self::Rgb(channels))
        } else {
            let mut values = Vec::with_capacity(height * width);
            for y in top..top + height {
                for x in left..left + width {
                    values.push(sample_raw_image(image, y, x, None)? as f32);
                }
            }
            Ok(Self::Mono(values))
        }
    }
}

fn sample_raw_image(
    image: &RawImage,
    y: usize,
    x: usize,
    channel: Option<usize>,
) -> CoreResult<f64> {
    let height = image.height();
    let width = image.width();
    if y >= height || x >= width {
        return Err(CoreError::invalid_data(
            "image sample index is outside shape",
        ));
    }
    Ok(match image {
        RawImage::Mono8 { data, .. } => f64::from(data[y * width + x]),
        RawImage::Mono16 { data, .. } => f64::from(data[y * width + x]),
        RawImage::MonoF32 { data, .. } => f64::from(data[y * width + x]),
        RawImage::MonoF64 { data, .. } => data[y * width + x],
        RawImage::Rgb8 { data, .. } => f64::from(data[(y * width + x) * 3 + channel.unwrap_or(1)]),
        RawImage::Rgb16 { data, .. } => f64::from(data[(y * width + x) * 3 + channel.unwrap_or(1)]),
    })
}

struct FrameResult {
    crop: CropPixels,
    origin: [i32; 2],
    centroid: [f64; 2],
    flux: f64,
    peak: f64,
    sharp_raw: f64,
    sharp_norm: f64,
    lap_norm: f64,
    included: bool,
    exclude_reason: String,
    background: Vec<f64>,
    static_mask: Option<Vec<u8>>,
    rgb_background: Option<[f64; 3]>,
}

fn edge_max(image: ArrayView2<'_, f64>) -> f64 {
    row_max(image, 0..2)
        .max(row_max(
            image,
            image.nrows().saturating_sub(2)..image.nrows(),
        ))
        .max(column_max(image, 0..2))
        .max(column_max(
            image,
            image.ncols().saturating_sub(2)..image.ncols(),
        ))
}

fn row_max(image: ArrayView2<'_, f64>, rows: Range<usize>) -> f64 {
    image
        .slice(ndarray::s![rows, ..])
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}

fn column_max(image: ArrayView2<'_, f64>, columns: Range<usize>) -> f64 {
    image
        .slice(ndarray::s![.., columns])
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}

pub fn extract_sequence(
    sequence: &FrameSequence,
    options: ExtractOptions,
) -> CoreResult<ExtractedDataset> {
    let info = sequence.info();
    let n_frames = sequence.len();
    if n_frames == 0 {
        return Err(CoreError::invalid_data("frame sequence is empty"));
    }
    let height = info.height;
    let width = info.width;
    let rgb_input = info.is_rgb;
    let is_color = if rgb_input { false } else { options.is_color };
    let even_height = (height / 2) * 2;
    let even_width = (width / 2) * 2;
    let maximum_square = even_height.min(even_width);
    let (crop_height, crop_width) = match options.crop_size {
        -2 => (even_height, even_width),
        value if value <= 0 => (maximum_square, maximum_square),
        value => {
            let size = ((value / 2) * 2).max(32).min(maximum_square as i32) as usize;
            (size, size)
        }
    };
    let native_full = crop_height == even_height && crop_width == even_width;
    let half_crop_y = crop_height / 2;
    let raw_max = info.raw_max;
    report(
        options.progress_cb.as_deref(),
        2,
        &format!("准备提取 {n_frames} 帧 ({width}×{height} -> {crop_width}×{crop_height})..."),
    );
    check_cancelled(options.cancel_flag.as_deref())?;

    let first = sequence.read_frame(0, None)?;
    let first_tracking = tracking_plane(&first.image, rgb_input)?;
    let mut timestamp_regions = if options.mode == TargetMode::Planet {
        find_timestamp_regions(first_tracking.view(), raw_max)
    } else {
        Vec::new()
    };
    let mut blocked_pixels: Option<Vec<bool>> = None;
    let mut static_centers = Vec::new();
    let mut y_band: Option<Range<usize>> = None;

    if options.mode == TargetMode::Transit {
        let sample_count = n_frames.min(31);
        let sample_indices = linspace_indices(n_frames, sample_count);
        report(
            options.progress_cb.as_deref(),
            5,
            &format!("凌过模式：采样 {sample_count} 帧计算静态背景中值..."),
        );
        let mut sample_planes = Vec::with_capacity(sample_count);
        for index in sample_indices {
            check_cancelled(options.cancel_flag.as_deref())?;
            let frame = if index == 0 {
                first_tracking.clone()
            } else {
                let image = sequence.read_frame(index, None)?.image;
                tracking_plane(&image, rgb_input)?
            };
            sample_planes.push(frame);
        }
        let mut background = Array2::<f64>::zeros((height, width));
        let mut values = Vec::with_capacity(sample_count);
        for y in 0..height {
            for x in 0..width {
                values.clear();
                values.extend(sample_planes.iter().map(|plane| plane[(y, x)]));
                background[(y, x)] = median(&values);
            }
        }
        timestamp_regions = find_timestamp_regions(background.view(), raw_max);
        let all_background = background.iter().copied().collect::<Vec<_>>();
        let sky_median = median(&all_background);
        let deviations = all_background
            .iter()
            .map(|value| (value - sky_median).abs())
            .collect::<Vec<_>>();
        let sky_mad = median(&deviations);
        let static_threshold = (10.0 * sky_mad).max(0.004 * raw_max);
        let mut raw_static = background
            .iter()
            .map(|value| *value - sky_median > static_threshold)
            .collect::<Vec<_>>();
        for region in &timestamp_regions {
            clear_region(&mut raw_static, width, region, false);
        }
        if raw_static.iter().any(|value| *value) {
            let mut neighbor_count = vec![0_u8; height * width];
            for y in 0..height {
                for x in 0..width {
                    let mut count = 0_u8;
                    for dy in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                        for dx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                            count += u8::from(raw_static[dy * width + dx]);
                        }
                    }
                    neighbor_count[y * width + x] = count;
                }
            }
            let extended = raw_static
                .iter()
                .zip(&neighbor_count)
                .map(|(raw, count)| *raw && *count >= 5)
                .collect::<Vec<_>>();
            let dilated_extended = dilate_mask(&extended, height, width, 14);
            let mut blocked = raw_static
                .iter()
                .zip(&dilated_extended)
                .map(|(raw, dilated)| *raw || *dilated)
                .collect::<Vec<_>>();
            if extended.iter().any(|value| *value) {
                let mut x_sum = 0.0;
                let mut y_sum = 0.0;
                let mut count = 0usize;
                for y in 0..height {
                    for x in 0..width {
                        if extended[y * width + x] {
                            x_sum += x as f64;
                            y_sum += y as f64;
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    static_centers.push([x_sum / count as f64, y_sum / count as f64]);
                    report(
                        options.progress_cb.as_deref(),
                        12,
                        &format!(
                            "检测到静态天体（例如背景行星）于 ({:.1}, {:.1})，已建立自动掩膜",
                            static_centers[0][0], static_centers[0][1]
                        ),
                    );
                }
            }
            for region in &timestamp_regions {
                clear_region(&mut blocked, width, region, false);
            }
            blocked_pixels = Some(blocked);
        }
        // Keep the background available to the frame workers.
        // The closure below owns this array.
        y_band = None;
        let transit_background = background;
        let blocked_arc = Arc::new(blocked_pixels);
        let transit_regions = timestamp_regions.clone();
        let crop_storage = if rgb_input {
            None
        } else {
            Some(Tensor3::<f32>::zeros(n_frames, crop_height, crop_width)?)
        };
        let rgb_storage = if rgb_input {
            Some(Tensor4::<f32>::zeros(n_frames, 3, crop_height, crop_width)?)
        } else {
            None
        };
        return process_compact_frames(
            sequence,
            options,
            info.kind,
            rgb_input,
            is_color,
            crop_height,
            crop_width,
            even_height,
            even_width,
            native_full,
            y_band,
            None,
            Some(transit_background),
            Arc::new(transit_regions),
            blocked_arc,
            static_centers,
            crop_storage,
            rgb_storage,
        );
    }

    if options.mode == TargetMode::Lunar {
        return process_lunar_frames(
            sequence,
            options,
            rgb_input,
            is_color,
            crop_height,
            crop_width,
            even_height,
            even_width,
            native_full,
            timestamp_regions,
            blocked_pixels,
            static_centers,
        );
    }

    let mut planet_guide = None;
    if n_frames > 1 && height.min(width) >= 4 {
        let sample_count = n_frames.min(15);
        let sample_indices = linspace_indices(n_frames, sample_count);
        let use_y_band =
            !native_full && info.kind != SequenceKind::Avi && height > crop_height * 2 + 120;
        let mut samples = Vec::with_capacity(sample_count);
        let mut sample_rows = Vec::new();
        report(
            options.progress_cb.as_deref(),
            5,
            &format!("行星模式正在用 {sample_count} 帧寻找位置持续的目标…"),
        );
        for index in sample_indices {
            check_cancelled(options.cancel_flag.as_deref())?;
            let plane = if index == 0 {
                first_tracking.clone()
            } else {
                let image = sequence.read_frame(index, None)?.image;
                tracking_plane(&image, rgb_input)?
            };
            samples.push(bin_planet_signal(plane.view(), &timestamp_regions, 0, 0));
            if use_y_band {
                sample_rows.push(brightest_binned_pixel(plane.view(), &timestamp_regions, 0, 0)?.0);
            }
        }
        let radius = (crop_height.min(crop_width) / 24).clamp(6, 12);
        planet_guide = planet_tracking_guide(&samples, raw_max, radius);
        if let Some(guide) = &planet_guide {
            report(
                options.progress_cb.as_deref(),
                11,
                &format!(
                    "已锁定行星搜索区域（X {}–{}，Y {}–{}）",
                    guide.cols.start, guide.cols.end, guide.rows.start, guide.rows.end
                ),
            );
            sample_rows.clear();
            sample_rows.push(guide.rows.start);
            sample_rows.push(guide.rows.end);
        }
        if use_y_band && !sample_rows.is_empty() {
            let margin = if planet_guide.is_some() {
                half_crop_y + 16
            } else {
                crop_height + 48
            };
            let yb0 = sample_rows
                .iter()
                .copied()
                .min()
                .unwrap_or(0)
                .saturating_sub(margin)
                .div_euclid(2)
                * 2;
            let yb1 =
                ((sample_rows.iter().copied().max().unwrap_or(0) + margin) / 2 * 2).min(height);
            if yb1.saturating_sub(yb0) < height.saturating_sub(40) && yb1 > yb0 {
                y_band = Some(yb0..yb1);
            }
        }
        if std::env::var_os("ASTRO_DRIZZLE_DEBUG_EXTRACT").is_some() {
            eprintln!(
                "planet_guide={} sample_rows={sample_rows:?} y_band={y_band:?}",
                planet_guide.is_some()
            );
        }
    }

    if !timestamp_regions.is_empty() {
        report(
            options.progress_cb.as_deref(),
            13,
            &format!(
                "已识别 {} 处画面时间码，并排除叠字区域",
                timestamp_regions.len()
            ),
        );
        let mut regions = blocked_pixels.unwrap_or_else(|| vec![false; height * width]);
        for region in &timestamp_regions {
            set_region(&mut regions, width, region, true);
        }
        blocked_pixels = Some(regions);
    }

    let blocked_arc = Arc::new(blocked_pixels);
    let transit_background = None;
    let planet_guide = planet_guide.map(Arc::new);
    let crop_storage = if rgb_input {
        None
    } else {
        Some(Tensor3::<f32>::zeros(n_frames, crop_height, crop_width)?)
    };
    let rgb_storage = if rgb_input {
        Some(Tensor4::<f32>::zeros(n_frames, 3, crop_height, crop_width)?)
    } else {
        None
    };
    process_compact_frames(
        sequence,
        options,
        info.kind,
        rgb_input,
        is_color,
        crop_height,
        crop_width,
        even_height,
        even_width,
        native_full,
        y_band,
        planet_guide,
        transit_background,
        Arc::new(timestamp_regions),
        blocked_arc,
        static_centers,
        crop_storage,
        rgb_storage,
    )
}

fn tracking_plane(image: &RawImage, rgb_input: bool) -> CoreResult<Array2<f64>> {
    raw_plane_f64(image, rgb_input.then_some(1))
}

fn report(callback: Option<&ProgressCallback>, percent: u8, message: &str) {
    if let Some(callback) = callback {
        callback(percent, message);
    }
}

fn check_cancelled(callback: Option<&CancelFlag>) -> CoreResult<()> {
    if callback.is_some_and(|callback| callback()) {
        Err(CoreError::Interrupted)
    } else {
        Ok(())
    }
}

fn clear_region(mask: &mut [bool], width: usize, region: &TimestampRegion, value: bool) {
    for y in region.rows.clone() {
        for x in region.cols.clone() {
            mask[y * width + x] = value;
        }
    }
}

fn set_region(mask: &mut [bool], width: usize, region: &TimestampRegion, value: bool) {
    for y in region.rows.clone() {
        for x in region.cols.clone() {
            mask[y * width + x] = value;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_lunar_frames(
    sequence: &FrameSequence,
    options: ExtractOptions,
    rgb_input: bool,
    is_color: bool,
    crop_height: usize,
    crop_width: usize,
    even_height: usize,
    even_width: usize,
    native_full: bool,
    timestamp_regions: Vec<TimestampRegion>,
    blocked_pixels: Option<Vec<bool>>,
    static_centers: Vec<[f64; 2]>,
) -> CoreResult<ExtractedDataset> {
    let info = sequence.info();
    let n_frames = sequence.len();
    let height = info.height;
    let width = info.width;
    let raw_max = info.raw_max;
    let half_crop_y = crop_height / 2;
    let half_crop_x = crop_width / 2;
    let step_bin = if even_height.max(even_width) > 1024 {
        4
    } else {
        2
    };
    let mut crop_storage = if rgb_input {
        None
    } else {
        Some(Tensor3::<f32>::zeros(n_frames, crop_height, crop_width)?)
    };
    let mut rgb_storage = if rgb_input {
        Some(Tensor4::<f32>::zeros(n_frames, 3, crop_height, crop_width)?)
    } else {
        None
    };
    let mut static_masks = if blocked_pixels.is_some() {
        Some(Tensor3::<u8>::zeros(n_frames, crop_height, crop_width)?)
    } else {
        None
    };
    let blocked_pixels = blocked_pixels.map(Arc::new);
    let mut origins = Vec::with_capacity(n_frames);
    let mut centroids = Vec::with_capacity(n_frames);
    let mut fluxes = Vec::with_capacity(n_frames);
    let mut peaks = Vec::with_capacity(n_frames);
    let mut sharp_raw_values = Vec::with_capacity(n_frames);
    let mut sharp_norm_values = Vec::with_capacity(n_frames);
    let mut lap_norm_values = Vec::with_capacity(n_frames);
    let mut included = vec![true; n_frames];
    let mut exclude_reasons = vec![String::new(); n_frames];
    let mut background_values = Vec::with_capacity(n_frames);
    let mut rgb_bg_values = rgb_input.then(|| vec![[0.0; 3]; n_frames]);
    let mut anchor: Option<Array2<f64>> = None;
    let mut anchor_dx = 0.0;
    let mut anchor_dy = 0.0;
    let step_report = (n_frames / 25).max(1);
    report(
        options.progress_cb.as_deref(),
        8,
        "月面模式：启动全画幅连续地貌漂移追踪...",
    );
    for frame_index in 0..n_frames {
        check_cancelled(options.cancel_flag.as_deref())?;
        let image = sequence.read_frame(frame_index, None)?.image;
        let plane = tracking_plane(&image, rgb_input)?;
        let current_bin = bin_luminance(plane.view(), even_height, even_width, step_bin);
        let (current_dx, current_dy) = if let Some(previous) = anchor.as_ref() {
            let (relative_dx, relative_dy) =
                phase_correlation_2d(previous.view(), current_bin.view())?;
            let dx = anchor_dx + relative_dx * step_bin as f64;
            let dy = anchor_dy + relative_dy * step_bin as f64;
            if relative_dx.hypot(relative_dy)
                > 0.20 * current_bin.nrows().min(current_bin.ncols()) as f64
            {
                anchor = Some(current_bin.clone());
                anchor_dx = dx;
                anchor_dy = dy;
            }
            (dx, dy)
        } else {
            anchor = Some(current_bin);
            (0.0, 0.0)
        };
        let center_x = even_width as f64 / 2.0 + current_dx;
        let center_y = even_height as f64 / 2.0 + current_dy;
        centroids.push([center_x, center_y]);
        let (x0, y0) = if native_full {
            (0, 0)
        } else {
            let desired_x = round_half_to_even((center_x - half_crop_x as f64) / 2.0) * 2;
            let desired_y = round_half_to_even((center_y - half_crop_y as f64) / 2.0) * 2;
            let x0 = desired_x.clamp(0, (even_width - crop_width) as i64) as usize;
            let y0 = desired_y.clamp(0, (even_height - crop_height) as i64) as usize;
            if center_x < half_crop_x as f64 * 0.5
                || center_x > even_width as f64 - half_crop_x as f64 * 0.5
                || center_y < half_crop_y as f64 * 0.5
                || center_y > even_height as f64 - half_crop_y as f64 * 0.5
                || (x0 as i64 - desired_x).abs() > (crop_width / 4) as i64
                || (y0 as i64 - desired_y).abs() > (crop_height / 4) as i64
            {
                included[frame_index] = false;
                exclude_reasons[frame_index] = "目标漂出画面".to_string();
            }
            (x0, y0)
        };
        let crop = CropPixels::from_image(&image, rgb_input, y0, x0, crop_height, crop_width)?;
        let tracking_crop = match &crop {
            CropPixels::Mono(values) => Array2::from_shape_vec(
                (crop_height, crop_width),
                values.iter().map(|value| f64::from(*value)).collect(),
            )
            .map_err(|error| CoreError::invalid_data(error.to_string()))?,
            CropPixels::Rgb(channels) => Array2::from_shape_vec(
                (crop_height, crop_width),
                channels[1].iter().map(|value| f64::from(*value)).collect(),
            )
            .map_err(|error| CoreError::invalid_data(error.to_string()))?,
        };
        let static_mask = blocked_pixels.as_ref().map(|blocked| {
            (0..crop_height * crop_width)
                .map(|index| {
                    let y = index / crop_width;
                    let x = index % crop_width;
                    u8::from(!blocked[(y0 + y) * width + x0 + x])
                })
                .collect::<Vec<_>>()
        });
        let mask_view = static_mask
            .as_ref()
            .and_then(|mask| ArrayView2::from_shape((crop_height, crop_width), mask).ok());
        let local_center_y = bit_depth_local_center(crop_height);
        let local_center_x = bit_depth_local_center(crop_width);
        let (sharp_raw, sharp_norm, lap_norm, background) = compute_sharpness_and_bg(
            tracking_crop.view(),
            local_center_y,
            local_center_x,
            is_color,
            options.bayer_pattern,
            mask_view,
            raw_max,
            TargetMode::Lunar,
        )?;
        fluxes.push(tracking_crop.mean().unwrap_or(0.0));
        peaks.push(
            tracking_crop
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
        );
        sharp_raw_values.push(sharp_raw);
        sharp_norm_values.push(sharp_norm);
        lap_norm_values.push(lap_norm);
        background_values.push(background);
        match &crop {
            CropPixels::Mono(values) => {
                if let Some(storage) = crop_storage.as_mut() {
                    storage.set_plane_f64(
                        frame_index,
                        &values
                            .iter()
                            .map(|value| f64::from(*value))
                            .collect::<Vec<_>>(),
                    )?;
                }
            }
            CropPixels::Rgb(channels) => {
                if let Some(storage) = rgb_storage.as_mut() {
                    for (channel, values) in channels.iter().enumerate() {
                        storage.set_channel_f64(
                            frame_index,
                            channel,
                            &values
                                .iter()
                                .map(|value| f64::from(*value))
                                .collect::<Vec<_>>(),
                        )?;
                    }
                }
                if let Some(storage) = crop_storage.as_mut() {
                    storage.set_plane_f64(
                        frame_index,
                        &channels[1]
                            .iter()
                            .map(|value| f64::from(*value))
                            .collect::<Vec<_>>(),
                    )?;
                }
            }
        }
        if let (Some(storage), Some(mask)) = (static_masks.as_mut(), static_mask) {
            storage.set_plane_f64(
                frame_index,
                &mask.into_iter().map(f64::from).collect::<Vec<_>>(),
            )?;
        }
        origins.push([x0 as i32, y0 as i32]);
        if (frame_index + 1) % step_report == 0 || frame_index + 1 == n_frames {
            let percent = 12 + (80 * (frame_index + 1) / n_frames) as u8;
            report(
                options.progress_cb.as_deref(),
                percent,
                &format!("月面提取与追踪 {} / {n_frames} 帧...", frame_index + 1),
            );
        }
    }
    if let Some(values) = rgb_bg_values.as_mut() {
        values.fill([0.0; 3]);
    }
    let timestamps_sec = sequence.timestamps()?;
    report(
        options.progress_cb.as_deref(),
        95,
        &format!(
            "提取完成：共 {n_frames} 帧，有效 {} 帧",
            included.iter().filter(|value| **value).count()
        ),
    );
    let crops = crop_storage.ok_or_else(|| CoreError::invalid_data("crop storage is missing"))?;
    let _ = timestamp_regions;
    Ok(ExtractedDataset {
        source_path: info.source_path,
        mode: TargetMode::Lunar,
        is_color,
        bayer_pattern: options.bayer_pattern,
        crop_size: crop_height.max(crop_width),
        raw_max,
        frame_names: info.frame_names,
        crops: MonoStack::F32(crops),
        rgb_crops: rgb_storage,
        origins,
        centroids,
        timestamps_sec,
        fluxes,
        peaks,
        sharp_raw: sharp_raw_values,
        sharp_norm: sharp_norm_values,
        lap_norm: lap_norm_values,
        included,
        exclude_reasons,
        bg_vals: background_values,
        static_masks,
        static_centers,
        sensor_width: width,
        sensor_height: height,
        crop_h: crop_height,
        crop_w: crop_width,
        rgb_bg_vals: rgb_bg_values,
    })
}

fn bin_luminance(
    image: ArrayView2<'_, f64>,
    even_height: usize,
    even_width: usize,
    step_bin: usize,
) -> Array2<f64> {
    let mut first = Array2::<f64>::zeros((even_height / 2, even_width / 2));
    for y in 0..first.nrows() {
        for x in 0..first.ncols() {
            first[(y, x)] = (image[(2 * y, 2 * x)]
                + image[(2 * y, 2 * x + 1)]
                + image[(2 * y + 1, 2 * x)]
                + image[(2 * y + 1, 2 * x + 1)])
                * 0.25;
        }
    }
    if step_bin == 4 {
        let height = (first.nrows() / 2) * 2;
        let width = (first.ncols() / 2) * 2;
        let mut second = Array2::<f64>::zeros((height / 2, width / 2));
        for y in 0..second.nrows() {
            for x in 0..second.ncols() {
                second[(y, x)] = (first[(2 * y, 2 * x)]
                    + first[(2 * y, 2 * x + 1)]
                    + first[(2 * y + 1, 2 * x)]
                    + first[(2 * y + 1, 2 * x + 1)])
                    * 0.25;
            }
        }
        second
    } else {
        first
    }
}

fn bit_depth_local_center(length: usize) -> usize {
    length / 2
}

#[allow(clippy::too_many_arguments)]
fn process_compact_frames(
    sequence: &FrameSequence,
    options: ExtractOptions,
    kind: SequenceKind,
    rgb_input: bool,
    is_color: bool,
    crop_height: usize,
    crop_width: usize,
    even_height: usize,
    even_width: usize,
    native_full: bool,
    y_band: Option<Range<usize>>,
    planet_guide: Option<Arc<PlanetGuide>>,
    transit_background: Option<Array2<f64>>,
    timestamp_regions: Arc<Vec<TimestampRegion>>,
    blocked_pixels: Arc<Option<Vec<bool>>>,
    static_centers: Vec<[f64; 2]>,
    mut crop_storage: Option<Tensor3<f32>>,
    mut rgb_storage: Option<Tensor4<f32>>,
) -> CoreResult<ExtractedDataset> {
    let info = sequence.info();
    let n_frames = sequence.len();
    let height = info.height;
    let width = info.width;
    let raw_max = info.raw_max;
    let half_crop_y = crop_height / 2;
    let half_crop_x = crop_width / 2;
    let transit_background = transit_background.map(Arc::new);
    let worker = |frame_index: usize| -> CoreResult<FrameResult> {
        check_cancelled(options.cancel_flag.as_deref())?;
        let mut read = sequence.read_frame(frame_index, y_band.clone())?;
        let mut y_offset = y_band.as_ref().map_or(0, |rows| rows.start);
        let band_height = read.image.height();
        let mut tracking = tracking_plane(&read.image, rgb_input)?;
        if let Some(background) = transit_background.as_deref() {
            for ((y, x), value) in tracking.indexed_iter_mut() {
                *value -= background[(y, x)];
            }
            for region in timestamp_regions.iter() {
                for y in region.rows.clone() {
                    for x in region.cols.clone() {
                        if y < tracking.nrows() && x < tracking.ncols() {
                            tracking[(y, x)] = 0.0;
                        }
                    }
                }
            }
        }
        let mut located = if let Some(guide) = planet_guide.as_deref() {
            locate_planet(tracking.view(), y_offset, guide, &timestamp_regions)?
        } else {
            brightest_binned_pixel(tracking.view(), &timestamp_regions, y_offset, 0)?
        };
        let local_y = located.0 - y_offset;
        if std::env::var_os("ASTRO_DRIZZLE_DEBUG_EXTRACT").is_some() {
            eprintln!(
                "frame={frame_index} band={:?} located={located:?} local_y={local_y}",
                y_band
            );
        }
        if y_band.is_some()
            && (local_y < half_crop_y + 12 || local_y + half_crop_y + 12 > band_height)
        {
            read = sequence.read_frame(frame_index, None)?;
            y_offset = 0;
            tracking = tracking_plane(&read.image, rgb_input)?;
            if let Some(background) = transit_background.as_deref() {
                for ((y, x), value) in tracking.indexed_iter_mut() {
                    *value -= background[(y, x)];
                }
                for region in timestamp_regions.iter() {
                    for y in region.rows.clone() {
                        for x in region.cols.clone() {
                            if y < tracking.nrows() && x < tracking.ncols() {
                                tracking[(y, x)] = 0.0;
                            }
                        }
                    }
                }
            }
            located = if let Some(guide) = planet_guide.as_deref() {
                locate_planet(tracking.view(), 0, guide, &timestamp_regions)?
            } else {
                brightest_binned_pixel(tracking.view(), &timestamp_regions, 0, 0)?
            };
        }
        let (center_x, center_y) = if options.mode == TargetMode::Transit {
            transit_center(
                tracking.view(),
                located.1,
                located.0,
                crop_width,
                crop_height,
            )
        } else {
            (located.1 as f64, located.0 as f64)
        };
        let center_x_near = round_half_to_even(center_x);
        let center_y_near = round_half_to_even(center_y);
        let (x0, y0) = if native_full {
            (0, 0)
        } else {
            let desired_x = (center_x_near - half_crop_x as i64).div_euclid(2) * 2;
            let desired_y = (center_y_near - half_crop_y as i64).div_euclid(2) * 2;
            (
                desired_x.clamp(0, (even_width - crop_width) as i64) as usize,
                desired_y.clamp(0, (even_height - crop_height) as i64) as usize,
            )
        };
        let y_in_image = y0 - y_offset;
        let crop = CropPixels::from_image(
            &read.image,
            rgb_input,
            y_in_image,
            x0,
            crop_height,
            crop_width,
        )?;
        let local_center_x = (center_x_near - x0 as i64).max(0) as usize;
        let local_center_y = (center_y_near - y0 as i64).max(0) as usize;
        let tracking_crop = match &crop {
            CropPixels::Mono(values) => Array2::from_shape_vec(
                (crop_height, crop_width),
                values.iter().map(|value| f64::from(*value)).collect(),
            )
            .map_err(|error| CoreError::invalid_data(error.to_string()))?,
            CropPixels::Rgb(channels) => Array2::from_shape_vec(
                (crop_height, crop_width),
                channels[1].iter().map(|value| f64::from(*value)).collect(),
            )
            .map_err(|error| CoreError::invalid_data(error.to_string()))?,
        };
        let detection_crop = tracking.slice(ndarray::s![
            y_in_image..y_in_image + crop_height,
            x0..x0 + crop_width
        ]);
        let mut static_mask = blocked_pixels.as_ref().as_ref().map(|blocked| {
            (0..crop_height * crop_width)
                .map(|index| {
                    let y = index / crop_width;
                    let x = index % crop_width;
                    u8::from(!blocked[(y0 + y) * width + x0 + x])
                })
                .collect::<Vec<_>>()
        });
        if let Some(guide) = planet_guide.as_deref() {
            let py = located.0 - y_offset;
            let px = located.1;
            let peak = if py + 1 < tracking.nrows() && px + 1 < tracking.ncols() {
                (tracking[(py, px)]
                    + tracking[(py, px + 1)]
                    + tracking[(py + 1, px)]
                    + tracking[(py + 1, px + 1)])
                    / 4.0
            } else {
                tracking[(py.min(tracking.nrows() - 1), px.min(tracking.ncols() - 1))]
            };
            if peak > 0.0
                && let Some(intruder) = planet_intruder_mask(tracking_crop.view(), peak)
            {
                if let Some(mask) = static_mask.as_mut() {
                    for (mask, intruder) in mask.iter_mut().zip(intruder) {
                        if intruder {
                            *mask = 0;
                        }
                    }
                } else {
                    static_mask = Some(
                        intruder
                            .into_iter()
                            .map(|intruder| u8::from(!intruder))
                            .collect(),
                    );
                }
            }
            let _ = guide;
        }
        let mask_view = static_mask
            .as_ref()
            .and_then(|mask| ArrayView2::from_shape((crop_height, crop_width), mask).ok());
        let (sharp_raw, sharp_norm, lap_norm, background) = compute_sharpness_and_bg(
            tracking_crop.view(),
            local_center_y.min(crop_height - 1),
            local_center_x.min(crop_width - 1),
            is_color,
            options.bayer_pattern,
            mask_view,
            raw_max,
            options.mode,
        )?;
        let rgb_background = if rgb_input {
            let sky_mask = outer_sky_mask(crop_height, crop_width, mask_view);
            let channels = match &crop {
                CropPixels::Rgb(channels) => channels,
                CropPixels::Mono(_) => unreachable!("RGB input produced a mono crop"),
            };
            let mut medians = [0.0; 3];
            for (channel, median) in medians.iter_mut().enumerate() {
                let values = sky_mask
                    .iter()
                    .enumerate()
                    .filter(|(_, valid)| **valid)
                    .map(|(index, _)| f64::from(channels[channel][index]))
                    .collect::<Vec<_>>();
                *median = crate::numeric::median(&values);
            }
            Some(medians)
        } else {
            None
        };
        let mean_background = background.iter().sum::<f64>() / background.len() as f64;
        let mut signal_patch = if options.mode == TargetMode::Transit {
            detection_crop.to_owned()
        } else {
            detection_crop.to_owned() - mean_background
        };
        if let Some(mask) = static_mask.as_ref()
            && options.mode != TargetMode::Transit
        {
            for (index, value) in signal_patch.iter_mut().enumerate() {
                if mask[index] == 0 {
                    *value = 0.0;
                }
            }
        }
        let cy0 = local_center_y.saturating_sub(32);
        let cy1 = (local_center_y + 32).min(crop_height);
        let cx0 = local_center_x.saturating_sub(32);
        let cx1 = (local_center_x + 32).min(crop_width);
        let noise_floor = if raw_max <= 300.0 {
            (0.008 * raw_max).max(3.0)
        } else {
            (0.0015 * raw_max).max(25.0)
        };
        let mut peak = f64::NEG_INFINITY;
        let mut weights_box = Vec::with_capacity((cy1 - cy0) * (cx1 - cx0));
        let mut weighted_x_values = Vec::with_capacity(weights_box.capacity());
        let mut weighted_y_values = Vec::with_capacity(weights_box.capacity());
        for y in cy0..cy1 {
            for x in cx0..cx1 {
                let value = signal_patch[(y, x)];
                peak = peak.max(value);
                let weight = (value - noise_floor).max(0.0);
                weights_box.push(weight);
                weighted_x_values.push(weight * x as f64);
                weighted_y_values.push(weight * y as f64);
            }
        }
        let flux = pairwise_sum(&weights_box);
        let weighted_x = pairwise_sum(&weighted_x_values);
        let weighted_y = pairwise_sum(&weighted_y_values);
        let (centroid, included, reason) = if options.mode == TargetMode::Transit {
            if flux <= 0.0 {
                ([center_x, center_y], false, "无目标/过暗".to_string())
            } else {
                let threshold = (0.05 * peak).max(0.01 * raw_max);
                let clipped = if native_full {
                    edge_max(detection_crop) > threshold
                } else {
                    (y0 == 0 && row_max(detection_crop, 0..2) > threshold)
                        || (y0 + crop_height >= height - 1
                            && row_max(detection_crop, crop_height - 2..crop_height) > threshold)
                        || (x0 == 0 && column_max(detection_crop, 0..2) > threshold)
                        || (x0 + crop_width >= width - 1
                            && column_max(detection_crop, crop_width - 2..crop_width) > threshold)
                };
                if clipped {
                    ([center_x, center_y], false, "画面边缘截断".to_string())
                } else {
                    ([center_x, center_y], true, String::new())
                }
            }
        } else if flux > 0.0 {
            (
                [x0 as f64 + weighted_x / flux, y0 as f64 + weighted_y / flux],
                true,
                String::new(),
            )
        } else {
            ([located.1 as f64, located.0 as f64], true, String::new())
        };
        Ok(FrameResult {
            crop,
            origin: [x0 as i32, y0 as i32],
            centroid,
            flux,
            peak,
            sharp_raw,
            sharp_norm,
            lap_norm,
            included,
            exclude_reason: reason,
            background,
            static_mask,
            rgb_background,
        })
    };

    let mut results = if kind == SequenceKind::Avi {
        (0..n_frames).map(&worker).collect::<CoreResult<Vec<_>>>()?
    } else {
        let batch_size = (n_frames / 20).clamp(1, 100);
        let mut all = Vec::with_capacity(n_frames);
        let mut completed = 0usize;
        while completed < n_frames {
            check_cancelled(options.cancel_flag.as_deref())?;
            let end = (completed + batch_size).min(n_frames);
            let batch = (completed..end)
                .into_par_iter()
                .map(&worker)
                .collect::<CoreResult<Vec<_>>>()?;
            all.extend(batch);
            completed = end;
            let percent = 15 + (75 * completed / n_frames) as u8;
            report(
                options.progress_cb.as_deref(),
                percent,
                &format!("已提取 {completed} / {n_frames} 帧..."),
            );
        }
        all
    };
    if options.mode == TargetMode::Transit && n_frames >= 3 {
        let positive_fluxes = results
            .iter()
            .filter(|result| result.included)
            .map(|result| result.flux)
            .collect::<Vec<_>>();
        if !positive_fluxes.is_empty() {
            let median_flux = median(&positive_fluxes);
            for result in &mut results {
                if result.included && result.flux < 0.20 * median_flux {
                    result.included = false;
                    result.exclude_reason = "无目标/过暗".to_string();
                }
            }
        }
    }

    let mut origins = Vec::with_capacity(n_frames);
    let mut centroids = Vec::with_capacity(n_frames);
    let mut fluxes = Vec::with_capacity(n_frames);
    let mut peaks = Vec::with_capacity(n_frames);
    let mut sharp_raw = Vec::with_capacity(n_frames);
    let mut sharp_norm = Vec::with_capacity(n_frames);
    let mut lap_norm = Vec::with_capacity(n_frames);
    let mut included = Vec::with_capacity(n_frames);
    let mut exclude_reasons = Vec::with_capacity(n_frames);
    let mut background = Vec::with_capacity(n_frames);
    let mut rgb_background = rgb_input.then(|| Vec::with_capacity(n_frames));
    let mut static_masks = if results.iter().any(|result| result.static_mask.is_some()) {
        Some(Tensor3::<u8>::zeros(n_frames, crop_height, crop_width)?)
    } else {
        None
    };
    for (index, result) in results.into_iter().enumerate() {
        match &result.crop {
            CropPixels::Mono(values) => {
                if let Some(storage) = crop_storage.as_mut() {
                    storage.set_plane_f64(
                        index,
                        &values
                            .iter()
                            .map(|value| f64::from(*value))
                            .collect::<Vec<_>>(),
                    )?;
                }
            }
            CropPixels::Rgb(channels) => {
                if let Some(storage) = rgb_storage.as_mut() {
                    for (channel, values) in channels.iter().enumerate() {
                        storage.set_channel_f64(
                            index,
                            channel,
                            &values
                                .iter()
                                .map(|value| f64::from(*value))
                                .collect::<Vec<_>>(),
                        )?;
                    }
                }
                if let Some(storage) = crop_storage.as_mut() {
                    storage.set_plane_f64(
                        index,
                        &channels[1]
                            .iter()
                            .map(|value| f64::from(*value))
                            .collect::<Vec<_>>(),
                    )?;
                }
            }
        }
        origins.push(result.origin);
        centroids.push(result.centroid);
        fluxes.push(result.flux);
        peaks.push(result.peak);
        sharp_raw.push(result.sharp_raw);
        sharp_norm.push(result.sharp_norm);
        lap_norm.push(result.lap_norm);
        included.push(result.included);
        exclude_reasons.push(result.exclude_reason);
        background.push(result.background);
        if let (Some(target), Some(value)) = (rgb_background.as_mut(), result.rgb_background) {
            target.push(value);
        }
        if let (Some(storage), Some(mask)) = (static_masks.as_mut(), result.static_mask) {
            storage.set_plane_f64(index, &mask.into_iter().map(f64::from).collect::<Vec<_>>())?;
        }
    }
    let timestamps_sec = sequence.timestamps()?;
    let info = sequence.info();
    let crops =
        crop_storage.ok_or_else(|| CoreError::invalid_data("internal crop storage is missing"))?;
    report(
        options.progress_cb.as_deref(),
        95,
        &format!(
            "提取完成：共 {n_frames} 帧，有效 {} 帧",
            included.iter().filter(|value| **value).count()
        ),
    );
    Ok(ExtractedDataset {
        source_path: info.source_path,
        mode: options.mode,
        is_color,
        bayer_pattern: options.bayer_pattern,
        crop_size: crop_height.max(crop_width),
        raw_max,
        frame_names: info.frame_names,
        crops: MonoStack::F32(crops),
        rgb_crops: rgb_storage,
        origins,
        centroids,
        timestamps_sec,
        fluxes,
        peaks,
        sharp_raw,
        sharp_norm,
        lap_norm,
        included,
        exclude_reasons,
        bg_vals: background,
        static_masks,
        static_centers,
        sensor_width: width,
        sensor_height: height,
        crop_h: crop_height,
        crop_w: crop_width,
        rgb_bg_vals: rgb_background,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::Path;

    use tempfile::tempdir;

    use super::{ExtractOptions, extract_sequence};
    use crate::{BayerPattern, FrameSequence, TargetMode};

    fn write_ser(
        path: &Path,
        width: usize,
        height: usize,
        color_id: u32,
        frames: &[Vec<u16>],
        timestamps: Option<&[i64]>,
    ) {
        let mut bytes = vec![0_u8; 178];
        bytes[..14].copy_from_slice(b"LUCAM-RECORDER");
        let fields = [
            0_u32,
            color_id,
            0,
            width as u32,
            height as u32,
            16,
            frames.len() as u32,
        ];
        for (index, value) in fields.into_iter().enumerate() {
            let start = 14 + index * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
        }
        let mut file = fs::File::create(path).expect("create SER");
        file.write_all(&bytes).expect("write SER header");
        for frame in frames {
            assert_eq!(frame.len(), width * height);
            for value in frame {
                file.write_all(&value.to_le_bytes()).expect("write pixel");
            }
        }
        if let Some(timestamps) = timestamps {
            assert_eq!(timestamps.len(), frames.len());
            for timestamp in timestamps {
                file.write_all(&timestamp.to_le_bytes())
                    .expect("write timestamp");
            }
        }
    }

    #[test]
    fn planet_drift_across_wide_sensor_tracks_centers() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("drift.ser");
        let height = 416;
        let width = 832;
        let centers = [
            [105.0, 190.0],
            [178.0, 192.0],
            [251.0, 194.0],
            [324.0, 196.0],
            [397.0, 198.0],
            [470.0, 200.0],
        ];
        let mut frames = Vec::new();
        for [center_x, center_y] in centers {
            let mut frame = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    let value = 1200.0
                        + 17000.0
                            * (-(((x as f64 - center_x).powi(2) + (y as f64 - center_y).powi(2))
                                / 100.0))
                                .exp();
                    frame.push(value.round() as u16);
                }
            }
            frames.push(frame);
        }
        write_ser(&path, width, height, 8, &frames, None);
        let sequence = FrameSequence::open(&path).expect("open SER");
        let dataset = extract_sequence(
            &sequence,
            ExtractOptions {
                mode: TargetMode::Planet,
                is_color: true,
                bayer_pattern: BayerPattern::Rggb,
                crop_size: 128,
                progress_cb: None,
                cancel_flag: None,
            },
        )
        .expect("extract");
        assert!(dataset.included.iter().all(|value| *value));
        for (actual, expected) in dataset.centroids.iter().zip(centers) {
            assert!(
                (actual[0] - expected[0]).abs() <= 0.5,
                "x {actual:?} != {expected:?}"
            );
            assert!(
                (actual[1] - expected[1]).abs() <= 0.5,
                "y {actual:?} != {expected:?}"
            );
        }
    }

    #[test]
    fn planet_guide_keeps_target_when_brighter_object_crosses() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("intruder.ser");
        let height = 416;
        let width = 832;
        let centers = [
            [411.0, 178.0],
            [412.0, 179.0],
            [413.0, 177.0],
            [414.0, 181.0],
            [415.0, 180.0],
            [416.0, 178.0],
            [417.0, 181.0],
            [418.0, 182.0],
            [419.0, 180.0],
        ];
        let passes = (80..=800).step_by(90).collect::<Vec<_>>();
        let mut frames = Vec::new();
        for ([center_x, center_y], pass_x) in centers.into_iter().zip(&passes) {
            let mut frame = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    let planet = 10200.0
                        * (-((x as f64 - center_x).powi(2) / 144.0
                            + (y as f64 - center_y).powi(2) / 100.0))
                            .exp();
                    let intruder = 59000.0
                        * (-((x as f64 - *pass_x as f64).powi(2) / 121.0
                            + (y as f64 - 226.0).powi(2) / 49.0))
                            .exp();
                    frame.push((1400.0 + planet + intruder).round() as u16);
                }
            }
            frames.push(frame);
        }
        write_ser(&path, width, height, 8, &frames, None);
        let sequence = FrameSequence::open(&path).expect("open SER");
        let dataset = extract_sequence(
            &sequence,
            ExtractOptions {
                mode: TargetMode::Planet,
                is_color: true,
                bayer_pattern: BayerPattern::Rggb,
                crop_size: 128,
                progress_cb: None,
                cancel_flag: None,
            },
        )
        .expect("extract");
        assert!(dataset.included.iter().all(|value| *value));
        for (actual, expected) in dataset.centroids.iter().zip(centers) {
            assert!((actual[0] - expected[0]).abs() <= 0.9);
            assert!((actual[1] - expected[1]).abs() <= 0.9);
        }
        assert!(dataset.origins.iter().flatten().all(|value| value % 2 == 0));
        let masks = dataset.static_masks.as_ref().expect("intruder masks");
        let mask = masks.frame(4).expect("frame mask");
        let [x0, y0] = dataset.origins[4];
        assert_eq!(mask[((226 - y0) as usize, (passes[4] - x0) as usize,)], 0);
        assert_eq!(
            mask[((180 - y0) as usize, (centers[4][0] as i32 - x0) as usize,)],
            1
        );
    }

    #[test]
    fn transit_tracks_real_near_edge_target_and_excludes_timestamp_glyphs() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("transit.ser");
        let height = 192;
        let width = 576;
        let mut frames = Vec::new();
        for _ in 0..8 {
            let mut frame = vec![0_u16; width * height];
            for y in 0..height {
                for x in 0..width {
                    let planet = 1200.0
                        + 18000.0
                            * (-(((x as f64 - 266.0).powi(2) + (y as f64 - 104.0).powi(2)) / 66.0))
                                .exp();
                    frame[y * width + x] = planet.round() as u16;
                }
            }
            frames.push(frame);
        }
        for frame in &mut frames {
            for y in (4..height).step_by(18) {
                for x in (4..width).step_by(18) {
                    frame[y * width + x] = 9000;
                }
            }
            for y in 0..20 {
                for x in 0..284 {
                    frame[y * width + x] = 0;
                }
            }
            for x in (8..110).step_by(18) {
                for y in 5..15 {
                    for xx in x..x + 7 {
                        frame[y * width + xx] = 65535;
                    }
                }
            }
        }
        for (index, frame) in frames.iter_mut().enumerate() {
            let x = 133 + 17 * index;
            for y in 5..15 {
                for xx in x..x + 7 {
                    frame[y * width + xx] = 65535;
                }
            }
        }
        let target_x = [333, 367, 401, 435, 469, 503];
        for (index, center_x) in target_x.into_iter().enumerate() {
            let frame = &mut frames[index + 1];
            for y in 0..height {
                for x in 0..width {
                    let target = 32000.0
                        * (-(((x as f64 - center_x as f64) / 5.0).powi(2)
                            + ((y as f64 - 13.0) / 3.0).powi(2)))
                        .exp();
                    frame[y * width + x] = frame[y * width + x].saturating_add(target as u16);
                }
            }
        }
        let ticks = (0..frames.len())
            .map(|index| index as i64 * 400_000)
            .collect::<Vec<_>>();
        write_ser(&path, width, height, 10, &frames, Some(&ticks));
        let sequence = FrameSequence::open(&path).expect("open SER");
        let dataset = extract_sequence(
            &sequence,
            ExtractOptions {
                mode: TargetMode::Transit,
                is_color: true,
                bayer_pattern: BayerPattern::Gbrg,
                crop_size: 128,
                progress_cb: None,
                cancel_flag: None,
            },
        )
        .expect("extract transit");
        let included = dataset
            .included
            .iter()
            .enumerate()
            .filter_map(|(index, value)| value.then_some(index))
            .collect::<Vec<_>>();
        assert_eq!(included, vec![1, 2, 3, 4, 5, 6]);
        for (actual, expected) in dataset.centroids[1..7]
            .iter()
            .map(|point| point[0])
            .zip(target_x)
        {
            assert!((actual - expected as f64).abs() <= 0.5);
        }
        for (index, actual) in dataset.timestamps_sec.iter().enumerate() {
            assert!((*actual - index as f64 / 25.0).abs() < 1e-9);
        }
    }
}
