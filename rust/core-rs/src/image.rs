use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::{CoreError, CoreResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RawPixelLayout {
    Mono8,
    Mono16,
    MonoF32,
    MonoF64,
    Rgb8,
    Rgb16,
}

impl RawPixelLayout {
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Mono8 | Self::Rgb8 => 1,
            Self::Mono16 | Self::Rgb16 => 2,
            Self::MonoF32 => 4,
            Self::MonoF64 => 8,
        }
    }

    pub const fn channels(self) -> usize {
        match self {
            Self::Mono8 | Self::Mono16 | Self::MonoF32 | Self::MonoF64 => 1,
            Self::Rgb8 | Self::Rgb16 => 3,
        }
    }
}

/// A typed, row-major image or image band in top-down coordinates.
#[derive(Debug, Clone, PartialEq)]
pub enum RawImage {
    Mono8 {
        width: usize,
        height: usize,
        data: Vec<u8>,
    },
    Mono16 {
        width: usize,
        height: usize,
        data: Vec<u16>,
    },
    MonoF32 {
        width: usize,
        height: usize,
        data: Vec<f32>,
    },
    MonoF64 {
        width: usize,
        height: usize,
        data: Vec<f64>,
    },
    Rgb8 {
        width: usize,
        height: usize,
        data: Vec<u8>,
    },
    Rgb16 {
        width: usize,
        height: usize,
        data: Vec<u16>,
    },
}

impl RawImage {
    pub fn mono8(width: usize, height: usize, data: Vec<u8>) -> CoreResult<Self> {
        validate_len(width, height, 1, data.len())?;
        Ok(Self::Mono8 {
            width,
            height,
            data,
        })
    }

    pub fn mono16(width: usize, height: usize, data: Vec<u16>) -> CoreResult<Self> {
        validate_len(width, height, 1, data.len())?;
        Ok(Self::Mono16 {
            width,
            height,
            data,
        })
    }

    pub fn mono_f32(width: usize, height: usize, data: Vec<f32>) -> CoreResult<Self> {
        validate_len(width, height, 1, data.len())?;
        Ok(Self::MonoF32 {
            width,
            height,
            data,
        })
    }

    pub fn mono_f64(width: usize, height: usize, data: Vec<f64>) -> CoreResult<Self> {
        validate_len(width, height, 1, data.len())?;
        Ok(Self::MonoF64 {
            width,
            height,
            data,
        })
    }

    pub fn rgb8(width: usize, height: usize, data: Vec<u8>) -> CoreResult<Self> {
        validate_len(width, height, 3, data.len())?;
        Ok(Self::Rgb8 {
            width,
            height,
            data,
        })
    }

    pub fn rgb16(width: usize, height: usize, data: Vec<u16>) -> CoreResult<Self> {
        validate_len(width, height, 3, data.len())?;
        Ok(Self::Rgb16 {
            width,
            height,
            data,
        })
    }

    pub const fn layout(&self) -> RawPixelLayout {
        match self {
            Self::Mono8 { .. } => RawPixelLayout::Mono8,
            Self::Mono16 { .. } => RawPixelLayout::Mono16,
            Self::MonoF32 { .. } => RawPixelLayout::MonoF32,
            Self::MonoF64 { .. } => RawPixelLayout::MonoF64,
            Self::Rgb8 { .. } => RawPixelLayout::Rgb8,
            Self::Rgb16 { .. } => RawPixelLayout::Rgb16,
        }
    }

    pub const fn width(&self) -> usize {
        match self {
            Self::Mono8 { width, .. }
            | Self::Mono16 { width, .. }
            | Self::MonoF32 { width, .. }
            | Self::MonoF64 { width, .. }
            | Self::Rgb8 { width, .. }
            | Self::Rgb16 { width, .. } => *width,
        }
    }

    pub const fn height(&self) -> usize {
        match self {
            Self::Mono8 { height, .. }
            | Self::Mono16 { height, .. }
            | Self::MonoF32 { height, .. }
            | Self::MonoF64 { height, .. }
            | Self::Rgb8 { height, .. }
            | Self::Rgb16 { height, .. } => *height,
        }
    }

    pub const fn channels(&self) -> usize {
        self.layout().channels()
    }

    pub fn u8_data(&self) -> CoreResult<&[u8]> {
        match self {
            Self::Mono8 { data, .. } | Self::Rgb8 { data, .. } => Ok(data),
            _ => Err(CoreError::invalid_data(
                "requested u8 data from a non-u8 image",
            )),
        }
    }

    pub fn u16_data(&self) -> CoreResult<&[u16]> {
        match self {
            Self::Mono16 { data, .. } | Self::Rgb16 { data, .. } => Ok(data),
            _ => Err(CoreError::invalid_data(
                "requested u16 data from a non-u16 image",
            )),
        }
    }

    /// Crop a top-down row band without changing horizontal dimensions.
    pub fn row_band(&self, rows: Range<usize>) -> CoreResult<Self> {
        if rows.start > rows.end || rows.end > self.height() {
            return Err(CoreError::invalid_data(format!(
                "row band {}..{} is outside image height {}",
                rows.start,
                rows.end,
                self.height()
            )));
        }
        let band_height = rows.end - rows.start;
        let row_len = self.width() * self.channels();
        match self {
            Self::Mono8 { width, data, .. } => {
                let start = rows.start * row_len;
                let end = rows.end * row_len;
                Ok(Self::Mono8 {
                    width: *width,
                    height: band_height,
                    data: data[start..end].to_vec(),
                })
            }
            Self::Mono16 { width, data, .. } => {
                let start = rows.start * row_len;
                let end = rows.end * row_len;
                Ok(Self::Mono16 {
                    width: *width,
                    height: band_height,
                    data: data[start..end].to_vec(),
                })
            }
            Self::MonoF32 { width, data, .. } => {
                let start = rows.start * row_len;
                let end = rows.end * row_len;
                Ok(Self::MonoF32 {
                    width: *width,
                    height: band_height,
                    data: data[start..end].to_vec(),
                })
            }
            Self::MonoF64 { width, data, .. } => {
                let start = rows.start * row_len;
                let end = rows.end * row_len;
                Ok(Self::MonoF64 {
                    width: *width,
                    height: band_height,
                    data: data[start..end].to_vec(),
                })
            }
            Self::Rgb8 { width, data, .. } => {
                let start = rows.start * row_len;
                let end = rows.end * row_len;
                Ok(Self::Rgb8 {
                    width: *width,
                    height: band_height,
                    data: data[start..end].to_vec(),
                })
            }
            Self::Rgb16 { width, data, .. } => {
                let start = rows.start * row_len;
                let end = rows.end * row_len;
                Ok(Self::Rgb16 {
                    width: *width,
                    height: band_height,
                    data: data[start..end].to_vec(),
                })
            }
        }
    }
}

fn validate_len(width: usize, height: usize, channels: usize, actual: usize) -> CoreResult<()> {
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| CoreError::invalid_data("image dimensions overflow usize"))?;
    if actual != expected {
        return Err(CoreError::invalid_data(format!(
            "image has {actual} samples, expected {expected} for {width}x{height}x{channels}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::RawImage;

    #[test]
    fn row_band_preserves_top_down_order() {
        let image = RawImage::mono16(3, 3, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]).expect("valid image");
        let band = image.row_band(1..3).expect("valid band");
        assert_eq!(band.u16_data().expect("u16"), &[3, 4, 5, 6, 7, 8]);
        assert_eq!((band.width(), band.height()), (3, 2));
    }
}
