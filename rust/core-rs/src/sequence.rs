use std::collections::HashSet;
use std::ops::Range;
use std::path::{Path, PathBuf};

use glob::glob;
use serde::{Deserialize, Serialize};

use crate::avi::{AviInfo, AviReader};
use crate::fits::{FitsPixels, parse_fits_header, read_fits_frame_topdown};
use crate::ser::{FrameRead, SerInfo, SerReader};
use crate::{BayerPattern, CoreError, CoreResult, RawImage};

pub const BAYER_PATTERNS: [BayerPattern; 4] = BayerPattern::ALL;
pub const FITS_EXPORT_CREATOR: &str = "AstroDrizzle Studio";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SequenceKind {
    FitsDir,
    Ser,
    Avi,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceInfo {
    pub source_path: PathBuf,
    pub kind: SequenceKind,
    pub width: usize,
    pub height: usize,
    pub bitpix: i32,
    pub raw_max: f64,
    pub is_rgb: bool,
    pub is_bottom_up_fits: bool,
    pub detected_bayer: Option<BayerPattern>,
    pub frame_names: Vec<String>,
}

impl SequenceInfo {
    pub fn frame_count(&self) -> usize {
        self.frame_names.len()
    }
}

#[derive(Debug)]
pub struct FitsSequence {
    info: SequenceInfo,
    files: Vec<PathBuf>,
}

impl FitsSequence {
    pub fn open(source_path: impl AsRef<Path>) -> CoreResult<Self> {
        let source_path = source_path.as_ref();
        if !source_path.is_dir() {
            return Err(CoreError::invalid_data(format!(
                "FITS sequence path is not a directory: {}",
                source_path.display()
            )));
        }

        let mut found = Vec::new();
        for pattern in ["*.fit", "*.fits", "*.FIT", "*.FITS"] {
            let search = source_path.join(pattern);
            let search = search.to_str().ok_or_else(|| {
                CoreError::invalid_data(format!(
                    "FITS directory path is not valid UTF-8: {}",
                    source_path.display()
                ))
            })?;
            for entry in glob(search)
                .map_err(|error| CoreError::invalid_data(format!("invalid FITS glob: {error}")))?
            {
                let path = entry.map_err(|error| CoreError::Io(error.into()))?;
                if path.is_file() {
                    found.push(path);
                }
            }
        }

        let mut seen = HashSet::new();
        found.retain(|path| {
            let key = path
                .canonicalize()
                .unwrap_or_else(|_| path.to_path_buf())
                .to_string_lossy()
                .to_ascii_lowercase();
            seen.insert(key)
        });
        found.sort();

        let mut raw_fits = Vec::new();
        let mut prefixed_fits = Vec::new();
        let mut first_header = None;
        for path in found {
            let (header, _) = parse_fits_header(&path)?;
            if header.get("SWCREATE").map(String::as_str) == Some(FITS_EXPORT_CREATOR) {
                continue;
            }
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("AstroDrizzle_"))
            {
                if first_header.is_none() {
                    first_header = Some(header.clone());
                }
                prefixed_fits.push(path);
            } else {
                if raw_fits.is_empty() {
                    first_header = Some(header);
                }
                raw_fits.push(path);
            }
        }
        let files = if raw_fits.is_empty() {
            prefixed_fits
        } else {
            raw_fits
        };
        let header = first_header.ok_or_else(|| {
            CoreError::NoFitsFrames(format!(
                "文件夹中未找到原始 .fit / .fits 帧: {}",
                source_path.display()
            ))
        })?;
        let naxis = parse_header_i32(&header, "NAXIS").unwrap_or(2);
        if naxis != 2 {
            return Err(CoreError::invalid_data(
                "仅支持未 Debayer 的二维原始 FITS 帧 (NAXIS=2)",
            ));
        }
        let width = parse_header_usize(&header, "NAXIS1")?;
        let height = parse_header_usize(&header, "NAXIS2")?;
        let bitpix = parse_header_i32(&header, "BITPIX")?;
        let raw_max = match bitpix {
            8 => header
                .get("DATAMAX")
                .and_then(|value| value.parse().ok())
                .unwrap_or(255.0),
            16 => header
                .get("DATAMAX")
                .and_then(|value| value.parse().ok())
                .unwrap_or(65535.0),
            _ => 1.0,
        };
        let detected_bayer = header.get("BAYERPAT").and_then(|value| value.parse().ok());
        let frame_names = files
            .iter()
            .filter_map(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .collect();

        Ok(Self {
            info: SequenceInfo {
                source_path: source_path.to_path_buf(),
                kind: SequenceKind::FitsDir,
                width,
                height,
                bitpix,
                raw_max,
                is_rgb: false,
                is_bottom_up_fits: header
                    .get("ROWORDER")
                    .is_none_or(|value| !value.eq_ignore_ascii_case("TOP-DOWN")),
                detected_bayer,
                frame_names,
            },
            files,
        })
    }

    pub fn info(&self) -> &SequenceInfo {
        &self.info
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn read_frame(
        &self,
        index: usize,
        top_down_rows: Option<Range<usize>>,
    ) -> CoreResult<FrameRead> {
        let path = self.files.get(index).ok_or_else(|| {
            CoreError::invalid_data(format!(
                "FITS frame index {index} is outside 0..{}",
                self.files.len()
            ))
        })?;
        let frame = read_fits_frame_topdown(path, top_down_rows)?;
        let (header, _) = parse_fits_header(path)?;
        let timestamp_sec =
            crate::fits::parse_date_obs_seconds(header.get("DATE-OBS").map(String::as_str));
        let image = match frame.pixels {
            FitsPixels::U8(data) => RawImage::mono8(frame.width, frame.height, data)?,
            FitsPixels::U16(data) => RawImage::mono16(frame.width, frame.height, data)?,
            FitsPixels::I16(data) => RawImage::mono_f64(
                frame.width,
                frame.height,
                data.into_iter().map(f64::from).collect(),
            )?,
            FitsPixels::I32(data) => RawImage::mono_f64(
                frame.width,
                frame.height,
                data.into_iter().map(f64::from).collect(),
            )?,
            FitsPixels::F32(data) => RawImage::mono_f32(frame.width, frame.height, data)?,
            FitsPixels::F64(data) => RawImage::mono_f64(frame.width, frame.height, data)?,
        };
        Ok(FrameRead {
            image,
            timestamp_sec,
        })
    }

    /// Read DATE-OBS for every frame and normalize the sequence to seconds.
    pub fn timestamps(&self) -> CoreResult<Vec<f64>> {
        let mut timestamps = Vec::with_capacity(self.files.len());
        for path in &self.files {
            let (header, _) = parse_fits_header(path)?;
            timestamps.push(crate::fits::parse_date_obs_seconds(
                header.get("DATE-OBS").map(String::as_str),
            ));
        }
        if timestamps.iter().any(Option::is_none) {
            return Ok((0..self.files.len())
                .map(|index| index as f64 / 30.0)
                .collect());
        }
        let mut values = timestamps
            .into_iter()
            .map(|value| value.expect("checked above"))
            .collect::<Vec<_>>();
        let first = values[0];
        for index in 1..values.len() {
            if values[index] < values[index - 1] - 43_200.0 {
                for value in &mut values[index..] {
                    *value += 86_400.0;
                }
                break;
            }
        }
        for value in &mut values {
            *value -= first;
        }
        Ok(values)
    }
}

#[derive(Debug)]
pub enum FrameSequence {
    Fits(FitsSequence),
    Ser(SerReader),
    Avi(Box<AviReader>),
}

impl FrameSequence {
    pub fn open(source_path: impl AsRef<Path>) -> CoreResult<Self> {
        let source_path = source_path.as_ref();
        if source_path.is_dir() {
            return Ok(Self::Fits(FitsSequence::open(source_path)?));
        }
        let extension = source_path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match extension.as_str() {
            "ser" => Ok(Self::Ser(SerReader::open(source_path)?)),
            "avi" => Ok(Self::Avi(Box::new(AviReader::open(source_path)?))),
            _ => Err(CoreError::invalid_data(format!(
                "不支持的输入源: {}",
                source_path.display()
            ))),
        }
    }

    pub fn info(&self) -> SequenceInfo {
        match self {
            Self::Fits(sequence) => sequence.info().clone(),
            Self::Ser(reader) => ser_sequence_info(reader.info()),
            Self::Avi(reader) => avi_sequence_info(reader.info()),
        }
    }

    pub fn read_frame(
        &self,
        index: usize,
        top_down_rows: Option<Range<usize>>,
    ) -> CoreResult<FrameRead> {
        match self {
            Self::Fits(sequence) => sequence.read_frame(index, top_down_rows),
            Self::Ser(reader) => reader.read_frame(index, top_down_rows),
            Self::Avi(reader) => reader.read_frame(index, top_down_rows),
        }
    }

    pub fn timestamps(&self) -> CoreResult<Vec<f64>> {
        match self {
            Self::Fits(sequence) => sequence.timestamps(),
            Self::Ser(reader) => Ok(reader.timestamps()?.to_vec()),
            Self::Avi(reader) => Ok(reader.timestamps()?.to_vec()),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Fits(sequence) => sequence.len(),
            Self::Ser(reader) => reader.len(),
            Self::Avi(reader) => reader.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn close(&self) -> CoreResult<()> {
        match self {
            Self::Avi(reader) => reader.close(),
            Self::Fits(_) | Self::Ser(_) => Ok(()),
        }
    }
}

fn ser_sequence_info(info: &SerInfo) -> SequenceInfo {
    SequenceInfo {
        source_path: info.path.clone(),
        kind: SequenceKind::Ser,
        width: info.width,
        height: info.height,
        bitpix: i32::from(info.pixel_depth),
        raw_max: f64::from(info.raw_max),
        is_rgb: info.is_rgb(),
        is_bottom_up_fits: false,
        detected_bayer: info.color.detected_bayer(),
        frame_names: (1..=info.frame_count)
            .map(|index| format!("f{index:05}"))
            .collect(),
    }
}

fn avi_sequence_info(info: &AviInfo) -> SequenceInfo {
    SequenceInfo {
        source_path: info.path.clone(),
        kind: SequenceKind::Avi,
        width: info.width,
        height: info.height,
        bitpix: if info.pixel_depth <= 8 { 8 } else { 16 },
        raw_max: f64::from(info.raw_max),
        is_rgb: info.is_rgb,
        is_bottom_up_fits: false,
        detected_bayer: info.detected_bayer,
        frame_names: (1..=info.frame_count)
            .map(|index| format!("f{index:05}"))
            .collect(),
    }
}

fn parse_header_i32(header: &crate::FitsHeader, key: &str) -> CoreResult<i32> {
    header
        .get(key)
        .ok_or_else(|| CoreError::invalid_data(format!("FITS header is missing {key}")))?
        .parse()
        .map_err(|_| CoreError::invalid_data(format!("invalid FITS header {key}")))
}

fn parse_header_usize(header: &crate::FitsHeader, key: &str) -> CoreResult<usize> {
    let value = parse_header_i32(header, key)?;
    usize::try_from(value)
        .map_err(|_| CoreError::invalid_data(format!("negative FITS header {key}")))
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use tempfile::tempdir;

    use super::{FITS_EXPORT_CREATOR, FitsSequence, FrameSequence};
    use crate::{BayerPattern, FitsCard, FloatImage, RawImage, write_fits_float32};

    fn write_frame(path: &std::path::Path, date_obs: &str, sw_create: Option<&str>, value: f32) {
        let image = Array2::from_elem((2, 3), value);
        let mut cards = vec![
            FitsCard::text("DATE-OBS", date_obs, ""),
            FitsCard::text("BAYERPAT", "RGGB", ""),
        ];
        if let Some(sw_create) = sw_create {
            cards.push(FitsCard::text("SWCREATE", sw_create, ""));
        }
        write_fits_float32(path, FloatImage::Mono(image.view()), &cards).expect("write FITS");
    }

    #[test]
    fn scans_raw_frames_skips_exports_and_normalizes_midnight() {
        let temporary = tempdir().expect("temp dir");
        write_frame(
            &temporary.path().join("frame-0001.fit"),
            "2026-09-23T23:59:59.000",
            None,
            0.25,
        );
        write_frame(
            &temporary.path().join("frame-0002.fits"),
            "2026-09-24T00:00:01.000",
            None,
            0.5,
        );
        write_frame(
            &temporary.path().join("AstroDrizzle_export.fit"),
            "2026-09-24T00:00:02.000",
            Some(FITS_EXPORT_CREATOR),
            0.75,
        );

        let sequence = FitsSequence::open(temporary.path()).expect("open sequence");
        assert_eq!(sequence.len(), 2);
        assert_eq!(sequence.info().detected_bayer, Some(BayerPattern::Rggb));
        assert_eq!(sequence.info().bitpix, -32);
        assert_eq!(sequence.timestamps().expect("timestamps"), vec![0.0, 2.0]);
        let frame = sequence.read_frame(1, Some(1..2)).expect("read band");
        assert_eq!((frame.image.width(), frame.image.height()), (3, 1));
        match frame.image {
            RawImage::MonoF32 { data, .. } => assert_eq!(data, vec![0.5; 3]),
            other => panic!("unexpected image: {other:?}"),
        }
        assert_eq!(frame.timestamp_sec, Some(1.0));
    }

    #[test]
    fn unified_sequence_accepts_ser_paths() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("empty.ser");
        std::fs::write(path, []).expect("empty file");
        let result = FrameSequence::open(temporary.path().join("empty.ser"));
        assert!(result.is_err());
    }
}
