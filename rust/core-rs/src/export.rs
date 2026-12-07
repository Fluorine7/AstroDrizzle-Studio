use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};

use crate::numeric::percentile;
use crate::{CoreError, CoreResult};

pub const EXPORT_FILTERS: [&str; 3] = [
    "32-bit 线性 FITS (*.fit *.fits)",
    "16-bit 线性 TIFF (*.tif *.tiff)",
    "8-bit 预览 PNG (*.png)",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayStretch {
    Gamma,
    Arcsinh,
    Linear,
    None,
    Extreme,
}

impl DisplayStretch {
    pub fn parse(value: &str) -> CoreResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "gamma" => Ok(Self::Gamma),
            "arcsinh" => Ok(Self::Arcsinh),
            "linear" => Ok(Self::Linear),
            "none" => Ok(Self::None),
            "extreme" => Ok(Self::Extreme),
            _ => Err(CoreError::unsupported(format!(
                "unsupported display stretch: {value}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayImage {
    Mono(Array2<u8>),
    Rgb(Array3<u8>),
}

impl DisplayImage {
    pub fn dimensions(&self) -> [usize; 2] {
        match self {
            Self::Mono(image) => image.dim().into(),
            Self::Rgb(image) => {
                let (height, width, _) = image.dim();
                [height, width]
            }
        }
    }
}

pub fn apply_display_stretch(
    image: ArrayViewDKind<'_>,
    is_color: bool,
    stretch: DisplayStretch,
    gamma: f32,
    arcsinh_a: f32,
    white_balance: Option<[f32; 3]>,
) -> CoreResult<DisplayImage> {
    match image {
        ArrayViewDKind::Mono(view) if !is_color => {
            let mut values = view.mapv(|value| value.max(0.0));
            stretch_values(
                values
                    .as_slice_mut()
                    .ok_or_else(|| CoreError::invalid_data("array is not contiguous"))?,
                stretch,
                gamma,
                arcsinh_a,
                None,
            );
            let output = values.mapv(to_u8);
            Ok(DisplayImage::Mono(output))
        }
        ArrayViewDKind::Rgb(view) if is_color => {
            let (_, _, channels) = view.dim();
            if channels != 3 {
                return Err(CoreError::invalid_data(format!(
                    "color display expects 3 channels, got {channels}"
                )));
            }
            let mut values = view.mapv(|value| value.max(0.0));
            if let Some(white_balance) = white_balance {
                for ((_, _, channel), value) in values.indexed_iter_mut() {
                    *value *= white_balance[channel];
                }
            }
            stretch_color_values(
                values
                    .as_slice_mut()
                    .ok_or_else(|| CoreError::invalid_data("array is not contiguous"))?,
                stretch,
                gamma,
                arcsinh_a,
            );
            let output = values.mapv(to_u8);
            Ok(DisplayImage::Rgb(output))
        }
        _ => Err(CoreError::invalid_data(
            "display image dimensionality does not match color mode",
        )),
    }
}

pub enum ArrayViewDKind<'a> {
    Mono(ArrayView2<'a, f32>),
    Rgb(ArrayView3<'a, f32>),
}

fn stretch_values(
    values: &mut [f32],
    stretch: DisplayStretch,
    gamma: f32,
    arcsinh_a: f32,
    _white_balance: Option<[f32; 3]>,
) {
    let statistics = sampled_values(values, values.len());
    match stretch {
        DisplayStretch::None => {
            for value in values {
                *value = value.clamp(0.0, 1.0);
            }
        }
        DisplayStretch::Extreme => {
            let maximum = (percentile(&statistics, 0.9998) as f32 * 0.025).max(1e-5);
            for value in values {
                *value = (*value / maximum).clamp(0.0, 1.0).powf(0.65);
            }
        }
        _ => {
            normalize_values(values, &statistics);
            apply_stretch_mode(values, stretch, gamma, arcsinh_a);
        }
    }
}

fn stretch_color_values(values: &mut [f32], stretch: DisplayStretch, gamma: f32, arcsinh_a: f32) {
    let statistics = sampled_values(values, values.len());
    match stretch {
        DisplayStretch::None => {
            for value in values {
                *value = value.clamp(0.0, 1.0);
            }
        }
        DisplayStretch::Extreme => {
            let maximum = (percentile(&statistics, 0.9998) as f32 * 0.025).max(1e-5);
            for value in values {
                *value = (*value / maximum).clamp(0.0, 1.0).powf(0.65);
            }
        }
        _ => {
            normalize_values(values, &statistics);
            if stretch == DisplayStretch::Arcsinh {
                let denominator = arcsinh_a.asinh();
                let (pixels, _) = values.as_chunks_mut::<3>();
                for pixel in pixels {
                    let luminance = 0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2];
                    let gain = if luminance > 1e-9 {
                        (arcsinh_a * luminance).asinh() / (denominator * luminance.max(1e-9))
                    } else {
                        arcsinh_a / denominator
                    };
                    for value in pixel {
                        *value = (*value * gain).clamp(0.0, 1.0).powf(0.90);
                    }
                }
            } else {
                apply_stretch_mode(values, stretch, gamma, arcsinh_a);
            }
        }
    }
}

fn normalize_values(values: &mut [f32], statistics: &[f64]) {
    let maximum = percentile(statistics, 0.9999).max(1e-6) as f32;
    for value in values {
        *value = (*value / maximum).clamp(0.0, 1.0);
    }
}

fn apply_stretch_mode(values: &mut [f32], stretch: DisplayStretch, gamma: f32, arcsinh_a: f32) {
    match stretch {
        DisplayStretch::Gamma => {
            for value in values {
                *value = value.powf(gamma);
            }
        }
        DisplayStretch::Arcsinh => {
            let denominator = arcsinh_a.asinh();
            for value in values {
                *value = (arcsinh_a * *value).asinh() / denominator;
                *value = value.powf(0.90);
            }
        }
        DisplayStretch::Linear => {}
        DisplayStretch::None | DisplayStretch::Extreme => {}
    }
}

fn sampled_values(values: &[f32], pixel_count: usize) -> Vec<f64> {
    let stride = if pixel_count > 1_000_000 {
        ((pixel_count as f64 / 400_000.0).sqrt() as usize).max(1)
    } else {
        1
    };
    values
        .iter()
        .step_by(stride)
        .map(|value| f64::from(*value))
        .collect()
}

fn to_u8(value: f32) -> u8 {
    let rounded = (f64::from(value) * 255.0).round_ties_even();
    rounded.clamp(0.0, 255.0) as u8
}

pub fn save_preview_png(
    path: impl AsRef<Path>,
    image: ArrayViewDKind<'_>,
    is_color: bool,
    stretch: DisplayStretch,
    gamma: f32,
    arcsinh_a: f32,
    white_balance: Option<[f32; 3]>,
) -> CoreResult<()> {
    let display = apply_display_stretch(image, is_color, stretch, gamma, arcsinh_a, white_balance)?;
    match display {
        DisplayImage::Mono(image) => {
            let (height, width) = image.dim();
            let data = image.into_raw_vec_and_offset().0;
            image::save_buffer(
                path,
                &data,
                width as u32,
                height as u32,
                image::ColorType::L8,
            )
            .map_err(|error| CoreError::invalid_data(error.to_string()))?;
        }
        DisplayImage::Rgb(image) => {
            let (height, width, channels) = image.dim();
            if channels != 3 {
                return Err(CoreError::invalid_data(
                    "PNG RGB image must have 3 channels",
                ));
            }
            let data = image.into_raw_vec_and_offset().0;
            image::save_buffer(
                path,
                &data,
                width as u32,
                height as u32,
                image::ColorType::Rgb8,
            )
            .map_err(|error| CoreError::invalid_data(error.to_string()))?;
        }
    }
    Ok(())
}

pub fn write_tiff_uint16(
    path: impl AsRef<Path>,
    image: ArrayViewDKind<'_>,
    is_color: bool,
) -> CoreResult<()> {
    let (height, width, samples, pixels) = match image {
        ArrayViewDKind::Mono(view) if !is_color => {
            let (height, width) = view.dim();
            let pixels = view
                .iter()
                .map(|value| {
                    (f64::from(*value) * 65535.0)
                        .round_ties_even()
                        .clamp(0.0, 65535.0) as u16
                })
                .collect::<Vec<_>>();
            (height, width, 1_usize, pixels)
        }
        ArrayViewDKind::Rgb(view) if is_color => {
            let (height, width, channels) = view.dim();
            if channels != 3 {
                return Err(CoreError::invalid_data("color TIFF expects 3 channels"));
            }
            let pixels = view
                .iter()
                .map(|value| {
                    (f64::from(*value) * 65535.0)
                        .round_ties_even()
                        .clamp(0.0, 65535.0) as u16
                })
                .collect::<Vec<_>>();
            (height, width, 3_usize, pixels)
        }
        _ => {
            return Err(CoreError::invalid_data(
                "TIFF image dimensionality does not match color mode",
            ));
        }
    };
    let pixel_bytes = pixels
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let entries = 12_u16;
    let ifd_offset = 8_u32;
    let extra_offset = ifd_offset + 2 + u32::from(entries) * 12 + 4;
    let (bits_per_sample_offset, x_resolution_offset) = if samples == 3 {
        (extra_offset, extra_offset + 6)
    } else {
        (16, extra_offset)
    };
    let y_resolution_offset = x_resolution_offset + 8;
    let data_offset = y_resolution_offset + 8;
    let photometric = if samples == 3 { 2_u32 } else { 1_u32 };
    let entries_data = [
        (256_u16, 4_u16, 1_u32, width as u32),
        (257, 4, 1, height as u32),
        (258, 3, samples as u32, bits_per_sample_offset),
        (259, 3, 1, 1),
        (262, 3, 1, photometric),
        (273, 4, 1, data_offset),
        (277, 3, 1, samples as u32),
        (278, 4, 1, height as u32),
        (279, 4, 1, pixel_bytes.len() as u32),
        (282, 5, 1, x_resolution_offset),
        (283, 5, 1, y_resolution_offset),
        (296, 3, 1, 2),
    ];
    let mut file = File::create(path)?;
    file.write_all(b"II")?;
    file.write_all(&42_u16.to_le_bytes())?;
    file.write_all(&ifd_offset.to_le_bytes())?;
    file.write_all(&entries.to_le_bytes())?;
    for (tag, kind, count, value) in entries_data {
        if kind == 3 && count == 1 {
            file.write_all(&tag.to_le_bytes())?;
            file.write_all(&kind.to_le_bytes())?;
            file.write_all(&count.to_le_bytes())?;
            file.write_all(&(value as u16).to_le_bytes())?;
            file.write_all(&0_u16.to_le_bytes())?;
        } else {
            file.write_all(&tag.to_le_bytes())?;
            file.write_all(&kind.to_le_bytes())?;
            file.write_all(&count.to_le_bytes())?;
            file.write_all(&value.to_le_bytes())?;
        }
    }
    file.write_all(&0_u32.to_le_bytes())?;
    if samples == 3 {
        for _ in 0..3 {
            file.write_all(&16_u16.to_le_bytes())?;
        }
    }
    file.write_all(&72_u32.to_le_bytes())?;
    file.write_all(&1_u32.to_le_bytes())?;
    file.write_all(&72_u32.to_le_bytes())?;
    file.write_all(&1_u32.to_le_bytes())?;
    file.write_all(&pixel_bytes)?;
    Ok(())
}

pub fn export_source_stem(source_path: &str) -> String {
    let normalized = source_path.trim();
    if normalized.is_empty() {
        return "AstroDrizzle".to_string();
    }
    let path = PathBuf::from(normalized);
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("AstroDrizzle");
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let stem =
        if path.is_file() || matches!(extension.as_str(), "avi" | "ser" | "fit" | "fits" | "fts") {
            Path::new(name)
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or(name)
        } else {
            name
        };
    let cleaned = stem.trim();
    if cleaned.is_empty() {
        "AstroDrizzle".to_string()
    } else {
        cleaned.to_string()
    }
}

pub fn resolve_export_target(path: &str, selected_filter: &str) -> (String, &'static str) {
    let extension = Path::new(path)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "fit" | "fits" | "fts" => return (path.to_string(), "fits"),
        "tif" | "tiff" => return (path.to_string(), "tiff"),
        "png" => return (path.to_string(), "png"),
        _ => {}
    }
    let filter = selected_filter.to_ascii_uppercase();
    if filter.contains("TIFF") {
        (format!("{path}.tif"), "tiff")
    } else if filter.contains("PNG") {
        (format!("{path}.png"), "png")
    } else {
        (format!("{path}.fit"), "fits")
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use tempfile::tempdir;

    use super::{
        ArrayViewDKind, DisplayStretch, apply_display_stretch, export_source_stem,
        resolve_export_target, write_tiff_uint16,
    };

    #[test]
    fn none_stretch_preserves_linear_level() {
        let image = Array2::from_shape_vec((2, 2), vec![0.0_f32, 0.25, 0.5, 1.0]).expect("array");
        let stretched = apply_display_stretch(
            ArrayViewDKind::Mono(image.view()),
            false,
            DisplayStretch::None,
            0.55,
            12.0,
            None,
        )
        .expect("stretch");
        match stretched {
            super::DisplayImage::Mono(values) => {
                assert_eq!(values, ndarray::array![[0_u8, 64], [128, 255]]);
            }
            _ => panic!("unexpected color output"),
        }
    }

    #[test]
    fn stretch_modes_match_python_reference() {
        let image =
            Array2::from_shape_vec((1, 5), vec![0.0_f32, 0.05, 0.2, 0.5, 1.0]).expect("array");
        let expected = [
            (DisplayStretch::None, [0_u8, 13, 51, 128, 255]),
            (DisplayStretch::Gamma, [0, 49, 105, 174, 255]),
            (DisplayStretch::Linear, [0, 13, 51, 128, 255]),
            (DisplayStretch::Arcsinh, [0, 54, 138, 205, 255]),
            (DisplayStretch::Extreme, [0, 255, 255, 255, 255]),
        ];
        for (mode, expected) in expected {
            let stretched = apply_display_stretch(
                ArrayViewDKind::Mono(image.view()),
                false,
                mode,
                0.55,
                12.0,
                None,
            )
            .expect("stretch");
            match stretched {
                super::DisplayImage::Mono(values) => {
                    assert_eq!(values.iter().copied().collect::<Vec<_>>(), expected);
                }
                _ => panic!("unexpected color output"),
            }
        }
    }

    #[test]
    fn export_names_match_python_contract() {
        assert_eq!(export_source_stem("/Users/test/月亮.avi"), "月亮");
        assert_eq!(
            export_source_stem("/Users/test/2026-12-02-1051_8-Saturn/"),
            "2026-12-02-1051_8-Saturn"
        );
        assert_eq!(export_source_stem(""), "AstroDrizzle");
        assert_eq!(
            resolve_export_target("base", "PNG"),
            ("base.png".to_string(), "png")
        );
        assert_eq!(
            resolve_export_target("base.tiff", "FITS"),
            ("base.tiff".to_string(), "tiff")
        );
    }

    #[test]
    fn writes_readable_16_bit_tiff() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("image.tif");
        let image = Array2::from_shape_vec((2, 2), vec![0.0_f32, 0.5, 0.75, 1.0]).expect("array");
        write_tiff_uint16(&path, ArrayViewDKind::Mono(image.view()), false).expect("TIFF");
        let decoded = image::open(path).expect("decode TIFF");
        assert_eq!(
            decoded.as_luma16().expect("16-bit gray").get_pixel(1, 0).0[0],
            32768
        );
    }
}
