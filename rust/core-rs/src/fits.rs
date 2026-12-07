use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

use ndarray::{ArrayView2, ArrayView3};
use serde::{Deserialize, Serialize};

use crate::{CoreError, CoreResult};

const FITS_BLOCK_BYTES: usize = 2880;
const FITS_CARD_BYTES: usize = 80;

pub type FitsHeader = HashMap<String, String>;

/// Parse an ISO `DATE-OBS` value into seconds of day.
pub fn parse_date_obs_seconds(date: Option<&str>) -> Option<f64> {
    let date = date?;
    let time = date.split_once('T')?.1;
    let mut parts = time.split(':');
    let hour: i32 = parts.next()?.parse().ok()?;
    let minute: i32 = parts.next()?.parse().ok()?;
    let second: f64 = parts.next()?.parse().ok()?;
    Some(hour as f64 * 3600.0 + minute as f64 * 60.0 + second)
}

#[derive(Debug, Clone, PartialEq)]
pub enum FitsPixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl FitsPixels {
    pub fn len(&self) -> usize {
        match self {
            Self::U8(values) => values.len(),
            Self::U16(values) => values.len(),
            Self::I16(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitsFrame {
    pub width: usize,
    pub height: usize,
    pub pixels: FitsPixels,
}

#[derive(Debug, Clone)]
pub enum FloatImage<'a> {
    Mono(ArrayView2<'a, f32>),
    Rgb(ArrayView3<'a, f32>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FitsValue {
    Bool(bool),
    Integer(i64),
    Float(f64),
    Text(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitsCard {
    pub key: String,
    pub value: FitsValue,
    pub comment: String,
}

impl FitsCard {
    pub fn text(
        key: impl Into<String>,
        value: impl Into<String>,
        comment: impl Into<String>,
    ) -> Self {
        Self {
            key: key.into(),
            value: FitsValue::Text(value.into()),
            comment: comment.into(),
        }
    }
}

/// Parse a FITS ASCII header and return its data offset.
pub fn parse_fits_header(path: impl AsRef<Path>) -> CoreResult<(FitsHeader, u64)> {
    let mut file = File::open(path)?;
    parse_fits_header_reader(&mut file)
}

fn parse_fits_header_reader<R: Read>(reader: &mut R) -> CoreResult<(FitsHeader, u64)> {
    let mut header = HashMap::new();
    let mut offset = 0_u64;
    loop {
        let mut block = [0_u8; FITS_BLOCK_BYTES];
        reader.read_exact(&mut block).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                CoreError::invalid_data("unexpected EOF while reading FITS header")
            } else {
                CoreError::Io(error)
            }
        })?;
        offset += FITS_BLOCK_BYTES as u64;
        for card in block.as_chunks::<FITS_CARD_BYTES>().0 {
            let card = String::from_utf8_lossy(card);
            let key = card.get(..8).unwrap_or("").trim().to_string();
            if key == "END" {
                return Ok((header, offset));
            }
            if let Some((_, after_equals)) = card.split_once('=') {
                let value = after_equals
                    .split_once('/')
                    .map_or(after_equals, |(value, _)| value)
                    .trim()
                    .trim_matches(|character| character == '\'' || character == ' ');
                header.insert(key, value.to_string());
            }
        }
    }
}

pub fn read_fits_frame_topdown(
    path: impl AsRef<Path>,
    top_down_rows: Option<Range<usize>>,
) -> CoreResult<FitsFrame> {
    let mut file = File::open(path)?;
    let (header, data_offset) = parse_fits_header_reader(&mut file)?;
    let width = parse_usize_header(&header, "NAXIS1")?;
    let height = parse_usize_header(&header, "NAXIS2")?;
    let bitpix = parse_i32_header(&header, "BITPIX")?;
    let naxis = header
        .get("NAXIS")
        .map_or(Ok(2_i32), |value| parse_i32(value, "NAXIS"))?;
    if naxis != 2 {
        return Err(CoreError::invalid_data(
            "only two-dimensional raw FITS frames are supported",
        ));
    }
    let bzero = parse_f64_header(&header, "BZERO").unwrap_or(0.0);
    let bscale = parse_f64_header(&header, "BSCALE").unwrap_or(1.0);
    let bottom_up = header
        .get("ROWORDER")
        .is_none_or(|value| !value.eq_ignore_ascii_case("TOP-DOWN"));
    let rows = top_down_rows.unwrap_or(0..height);
    if rows.start > rows.end || rows.end > height {
        return Err(CoreError::invalid_data(format!(
            "FITS row band {}..{} is outside height {height}",
            rows.start, rows.end
        )));
    }

    let bytes_per_sample = match bitpix {
        8 => 1_usize,
        16 | -32 | 32 => 2_usize,
        other => {
            return Err(CoreError::unsupported(format!(
                "unsupported FITS BITPIX={other}"
            )));
        }
    };
    if bitpix == -32 || bitpix == 32 {
        // Both are four bytes; the branch above documents the supported values.
        return read_fits_wide(
            &mut file,
            data_offset,
            width,
            height,
            rows,
            bottom_up,
            bitpix,
            bscale,
            bzero,
        );
    }

    let row_count = rows.end - rows.start;
    let raw_start_row = if bottom_up {
        height - rows.end
    } else {
        rows.start
    };
    let offset = data_offset
        .checked_add(
            u64::try_from(raw_start_row)
                .map_err(|_| CoreError::invalid_data("FITS row start exceeds u64"))?
                .checked_mul(
                    u64::try_from(width)
                        .map_err(|_| CoreError::invalid_data("FITS width exceeds u64"))?
                        .checked_mul(bytes_per_sample as u64)
                        .ok_or_else(|| CoreError::invalid_data("FITS row bytes overflow u64"))?,
                )
                .ok_or_else(|| CoreError::invalid_data("FITS data offset overflows u64"))?,
        )
        .ok_or_else(|| CoreError::invalid_data("FITS data offset overflows u64"))?;
    let byte_count = width
        .checked_mul(row_count)
        .and_then(|pixels| pixels.checked_mul(bytes_per_sample))
        .ok_or_else(|| CoreError::invalid_data("FITS band size overflows usize"))?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0_u8; byte_count];
    file.read_exact(&mut bytes)?;
    if bottom_up && row_count > 1 {
        reverse_rows(&mut bytes, width, row_count, bytes_per_sample);
    }

    let pixels = if bitpix == 8 {
        if bscale != 1.0 || bzero != 0.0 {
            FitsPixels::F64(
                bytes
                    .into_iter()
                    .map(|value| value as f64 * bscale + bzero)
                    .collect(),
            )
        } else {
            FitsPixels::U8(bytes)
        }
    } else {
        let raw = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| i16::from_be_bytes(*chunk))
            .collect::<Vec<_>>();
        if bscale == 1.0 && bzero == 0.0 {
            FitsPixels::I16(raw)
        } else if (bzero - 32768.0).abs() < 1e-3 && (bscale - 1.0).abs() < 1e-6 {
            FitsPixels::U16(
                raw.into_iter()
                    .map(|value| (value as f64 + 32768.0).round().clamp(0.0, 65535.0) as u16)
                    .collect(),
            )
        } else {
            FitsPixels::F64(
                raw.into_iter()
                    .map(|value| value as f64 * bscale + bzero)
                    .collect(),
            )
        }
    };

    Ok(FitsFrame {
        width,
        height: row_count,
        pixels,
    })
}

#[allow(clippy::too_many_arguments)]
fn read_fits_wide(
    file: &mut File,
    data_offset: u64,
    width: usize,
    height: usize,
    rows: Range<usize>,
    bottom_up: bool,
    bitpix: i32,
    bscale: f64,
    bzero: f64,
) -> CoreResult<FitsFrame> {
    let row_count = rows.end - rows.start;
    let raw_start_row = if bottom_up {
        height - rows.end
    } else {
        rows.start
    };
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| CoreError::invalid_data("FITS row byte size overflows usize"))?;
    let offset = data_offset
        .checked_add(
            u64::try_from(raw_start_row)
                .map_err(|_| CoreError::invalid_data("FITS row start exceeds u64"))?
                .checked_mul(row_bytes as u64)
                .ok_or_else(|| CoreError::invalid_data("FITS row offset overflows u64"))?,
        )
        .ok_or_else(|| CoreError::invalid_data("FITS row offset overflows u64"))?;
    let byte_count = row_bytes
        .checked_mul(row_count)
        .ok_or_else(|| CoreError::invalid_data("FITS band size overflows usize"))?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0_u8; byte_count];
    file.read_exact(&mut bytes)?;
    if bottom_up && row_count > 1 {
        reverse_rows(&mut bytes, width, row_count, 4);
    }

    let transformed = bscale != 1.0 || bzero != 0.0;
    let pixels = if bitpix == -32 {
        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_bits(u32::from_be_bytes(*chunk)))
            .collect::<Vec<_>>();
        if transformed {
            FitsPixels::F64(
                values
                    .into_iter()
                    .map(|value| value as f64 * bscale + bzero)
                    .collect(),
            )
        } else {
            FitsPixels::F32(values)
        }
    } else {
        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i32::from_be_bytes(*chunk))
            .collect::<Vec<_>>();
        if transformed {
            FitsPixels::F64(
                values
                    .into_iter()
                    .map(|value| value as f64 * bscale + bzero)
                    .collect(),
            )
        } else {
            FitsPixels::I32(values)
        }
    };

    Ok(FitsFrame {
        width,
        height: row_count,
        pixels,
    })
}

fn reverse_rows(bytes: &mut [u8], width: usize, height: usize, bytes_per_sample: usize) {
    let row_bytes = width * bytes_per_sample;
    for top in 0..height / 2 {
        let bottom = height - 1 - top;
        for column in 0..row_bytes {
            bytes.swap(top * row_bytes + column, bottom * row_bytes + column);
        }
    }
}

fn parse_header_value<'a>(header: &'a FitsHeader, key: &str) -> CoreResult<&'a str> {
    header
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| CoreError::invalid_data(format!("FITS header is missing {key}")))
}

fn parse_i32_header(header: &FitsHeader, key: &str) -> CoreResult<i32> {
    parse_i32(parse_header_value(header, key)?, key)
}

fn parse_i32(value: &str, key: &str) -> CoreResult<i32> {
    value
        .trim()
        .parse()
        .map_err(|_| CoreError::invalid_data(format!("invalid FITS {key}: {value}")))
}

fn parse_usize_header(header: &FitsHeader, key: &str) -> CoreResult<usize> {
    let value = parse_i32_header(header, key)?;
    usize::try_from(value)
        .map_err(|_| CoreError::invalid_data(format!("negative FITS {key}: {value}")))
}

fn parse_f64_header(header: &FitsHeader, key: &str) -> CoreResult<f64> {
    let value = parse_header_value(header, key)?;
    value
        .parse()
        .map_err(|_| CoreError::invalid_data(format!("invalid FITS {key}: {value}")))
}

/// Write standard 32-bit float FITS in bottom-up row order.
pub fn write_fits_float32(
    path: impl AsRef<Path>,
    image: FloatImage<'_>,
    extra_cards: &[FitsCard],
) -> CoreResult<()> {
    let mut cards = Vec::new();
    let is_color = matches!(&image, FloatImage::Rgb(_));
    cards.push(format_card(
        "SIMPLE",
        &FitsValue::Bool(true),
        "Standard FITS format",
    ));
    cards.push(format_card(
        "BITPIX",
        &FitsValue::Integer(-32),
        "IEEE 32-bit floating point",
    ));

    let (width, height, data) = match image {
        FloatImage::Mono(image) => {
            let (height, width) = image.dim();
            cards.push(format_card(
                "NAXIS",
                &FitsValue::Integer(2),
                "2D Monochrome image",
            ));
            cards.push(format_card(
                "NAXIS1",
                &FitsValue::Integer(width as i64),
                "Width in pixels",
            ));
            cards.push(format_card(
                "NAXIS2",
                &FitsValue::Integer(height as i64),
                "Height in pixels",
            ));
            let mut data = Vec::with_capacity(width * height * 4);
            for y in (0..height).rev() {
                for x in 0..width {
                    data.extend_from_slice(&image[(y, x)].to_bits().to_be_bytes());
                }
            }
            (width, height, data)
        }
        FloatImage::Rgb(image) => {
            let (height, width, channels) = image.dim();
            if channels != 3 {
                return Err(CoreError::invalid_data(format!(
                    "color FITS expects 3 channels, got {channels}"
                )));
            }
            cards.push(format_card(
                "NAXIS",
                &FitsValue::Integer(3),
                "3D RGB image cube",
            ));
            cards.push(format_card(
                "NAXIS1",
                &FitsValue::Integer(width as i64),
                "Width in pixels",
            ));
            cards.push(format_card(
                "NAXIS2",
                &FitsValue::Integer(height as i64),
                "Height in pixels",
            ));
            cards.push(format_card(
                "NAXIS3",
                &FitsValue::Integer(3),
                "RGB planes (R, G, B)",
            ));
            let mut data = Vec::with_capacity(width * height * channels * 4);
            for channel in 0..channels {
                for y in (0..height).rev() {
                    for x in 0..width {
                        data.extend_from_slice(&image[(y, x, channel)].to_bits().to_be_bytes());
                    }
                }
            }
            (width, height, data)
        }
    };

    let _ = (width, height);
    cards.push(format_card("EXTEND", &FitsValue::Bool(true), ""));
    cards.push(format_card(
        "ROWORDER",
        &FitsValue::Text("BOTTOM-UP".to_string()),
        "Standard FITS / PixInsight row order",
    ));
    if is_color {
        cards.push(format_card(
            "CTYPE3",
            &FitsValue::Text("RGB".to_string()),
            "Color planes",
        ));
    }
    cards.push(format_card(
        "DATAMIN",
        &FitsValue::Float(0.0),
        "Normalized linear scale [0, 1]",
    ));
    cards.push(format_card(
        "DATAMAX",
        &FitsValue::Float(1.0),
        "Normalized linear scale [0, 1]",
    ));
    for card in extra_cards {
        cards.push(format_card(&card.key, &card.value, &card.comment));
    }
    cards.push(b"END".to_vec());

    let mut header = cards.into_iter().flatten().collect::<Vec<u8>>();
    let header_padding = (FITS_BLOCK_BYTES - (header.len() % FITS_BLOCK_BYTES)) % FITS_BLOCK_BYTES;
    header.extend(std::iter::repeat_n(b' ', header_padding));
    let data_padding = (FITS_BLOCK_BYTES - (data.len() % FITS_BLOCK_BYTES)) % FITS_BLOCK_BYTES;

    let mut file = File::create(path)?;
    file.write_all(&header)?;
    file.write_all(&data)?;
    file.write_all(&vec![0_u8; data_padding])?;
    Ok(())
}

fn format_card(key: &str, value: &FitsValue, comment: &str) -> Vec<u8> {
    let value = match value {
        FitsValue::Bool(value) => format!("{:>20}", if *value { "T" } else { "F" }),
        FitsValue::Integer(value) => format!("{value:>20}"),
        FitsValue::Float(value) => format_float_g(*value),
        FitsValue::Text(value) => format!("{: <20}", format!("'{value}'")),
    };
    let mut card = format!("{key:<8}= {value}");
    if !comment.is_empty() {
        card.push_str(" / ");
        card.push_str(comment);
    }
    let mut bytes = card
        .chars()
        .take(FITS_CARD_BYTES)
        .collect::<String>()
        .into_bytes();
    bytes.resize(FITS_CARD_BYTES, b' ');
    bytes
}

fn format_float_g(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let absolute = value.abs();
    if !(1e-4..1e10).contains(&absolute) {
        let mut scientific = format!("{value:.9E}");
        if let Some((mantissa, exponent)) = scientific.split_once('E') {
            let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
            scientific = format!("{mantissa}E{exponent}");
        }
        format!("{scientific:>20}")
    } else {
        let fixed = format!("{value:.10}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string();
        format!("{fixed:>20}")
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use ndarray::{Array2, Array3};
    use tempfile::tempdir;

    use super::{
        FitsPixels, FloatImage, parse_fits_header, read_fits_frame_topdown, write_fits_float32,
    };

    fn write_test_i16_fits(
        path: &std::path::Path,
        values_top_down: &[i16],
        width: usize,
        height: usize,
    ) {
        let mut cards = Vec::new();
        for line in [
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            &format!("NAXIS1  = {width:>20}"),
            &format!("NAXIS2  = {height:>20}"),
            "BZERO   =                32768",
            "END",
        ] {
            let mut card = line.as_bytes().to_vec();
            card.resize(80, b' ');
            cards.extend(card);
        }
        let padding = (2880 - cards.len() % 2880) % 2880;
        cards.extend(std::iter::repeat_n(b' ', padding));
        let mut file = std::fs::File::create(path).expect("create FITS");
        file.write_all(&cards).expect("write header");
        for row in values_top_down.chunks_exact(width).rev() {
            for value in row {
                let raw = *value as i32 - 32768;
                file.write_all(&(raw as i16).to_be_bytes())
                    .expect("write pixel");
            }
        }
    }

    #[test]
    fn reads_bottom_up_fits_bands_in_top_down_order() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("frame.fit");
        write_test_i16_fits(&path, &[1, 2, 3, 4, 5, 6], 3, 2);
        let frame = read_fits_frame_topdown(&path, Some(1..2)).expect("read FITS");
        assert_eq!((frame.width, frame.height), (3, 1));
        match frame.pixels {
            FitsPixels::U16(values) => assert_eq!(values, vec![4, 5, 6]),
            other => panic!("unexpected FITS pixels: {other:?}"),
        }
    }

    #[test]
    fn writes_mono_float_fits_and_rows_round_trip() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("mono.fits");
        let image =
            Array2::from_shape_vec((2, 3), vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).expect("array");
        write_fits_float32(&path, FloatImage::Mono(image.view()), &[]).expect("write FITS");
        let (header, _) = parse_fits_header(&path).expect("header");
        assert_eq!(header.get("BITPIX").expect("BITPIX"), "-32");
        assert_eq!(header.get("NAXIS2").expect("NAXIS2"), "2");
        let frame = read_fits_frame_topdown(&path, None).expect("read FITS");
        match frame.pixels {
            FitsPixels::F32(values) => {
                for (actual, expected) in values.iter().zip([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) {
                    assert!((*actual - expected).abs() < 1e-6);
                }
            }
            other => panic!("unexpected FITS pixels: {other:?}"),
        }
    }

    #[test]
    fn writes_color_fits_plane_order() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("color.fits");
        let image = Array3::zeros((2, 3, 3));
        write_fits_float32(&path, FloatImage::Rgb(image.view()), &[]).expect("write FITS");
        let (header, _) = parse_fits_header(&path).expect("header");
        assert_eq!(header.get("NAXIS").expect("NAXIS"), "3");
        assert_eq!(header.get("NAXIS3").expect("NAXIS3"), "3");
        assert_eq!(header.get("CTYPE3").expect("CTYPE3"), "RGB");
    }
}
