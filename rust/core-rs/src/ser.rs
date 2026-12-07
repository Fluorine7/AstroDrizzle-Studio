use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::image::RawImage;
use crate::{BayerPattern, CoreError, CoreResult};

const SER_HEADER_SIZE: u64 = 178;
const SER_MAGIC: &[u8; 14] = b"LUCAM-RECORDER";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerRgbOrder {
    Rgb,
    Bgr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerColor {
    Mono,
    Bayer(BayerPattern),
    Rgb(SerRgbOrder),
}

impl SerColor {
    pub fn from_id(color_id: u32) -> CoreResult<Self> {
        match color_id {
            0 => Ok(Self::Mono),
            8 => Ok(Self::Bayer(BayerPattern::Rggb)),
            9 => Ok(Self::Bayer(BayerPattern::Grbg)),
            10 => Ok(Self::Bayer(BayerPattern::Gbrg)),
            11 => Ok(Self::Bayer(BayerPattern::Bggr)),
            100 => Ok(Self::Rgb(SerRgbOrder::Rgb)),
            101 => Ok(Self::Rgb(SerRgbOrder::Bgr)),
            _ => Err(CoreError::unsupported(format!(
                "unsupported SER ColorID {color_id}"
            ))),
        }
    }

    pub const fn channels(self) -> usize {
        match self {
            Self::Mono | Self::Bayer(_) => 1,
            Self::Rgb(_) => 3,
        }
    }

    pub const fn detected_bayer(self) -> Option<BayerPattern> {
        match self {
            Self::Bayer(pattern) => Some(pattern),
            Self::Mono | Self::Rgb(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerInfo {
    pub path: PathBuf,
    pub version: u32,
    pub width: usize,
    pub height: usize,
    pub pixel_depth: u8,
    pub color_id: u32,
    pub color: SerColor,
    pub little_endian: bool,
    pub frame_count: usize,
    pub has_timestamps: bool,
    pub expected_data_end: u64,
    pub raw_max: u32,
}

impl SerInfo {
    pub fn bytes_per_sample(&self) -> usize {
        if self.pixel_depth <= 8 { 1 } else { 2 }
    }

    pub fn bytes_per_frame(&self) -> usize {
        self.width
            .saturating_mul(self.height)
            .saturating_mul(self.color.channels())
            .saturating_mul(self.bytes_per_sample())
    }

    pub fn is_rgb(&self) -> bool {
        matches!(self.color, SerColor::Rgb(_))
    }
}

#[derive(Debug)]
pub struct SerReader {
    info: SerInfo,
    timestamps: Mutex<Option<Arc<[f64]>>>,
}

#[derive(Debug, Clone)]
pub struct FrameRead {
    pub image: RawImage,
    pub timestamp_sec: Option<f64>,
}

impl SerReader {
    pub fn open(path: impl AsRef<Path>) -> CoreResult<Self> {
        let path = path.as_ref();
        let mut file = File::open(path)?;
        let mut header = [0_u8; SER_HEADER_SIZE as usize];
        file.read_exact(&mut header).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                CoreError::invalid_data("SER header is truncated")
            } else {
                CoreError::Io(error)
            }
        })?;
        if &header[..14] != SER_MAGIC {
            return Err(CoreError::invalid_data(
                "SER header magic is invalid or the file is truncated",
            ));
        }

        let version = read_u32_le(&header[14..18]);
        let color_id = read_u32_le(&header[18..22]);
        let endian_flag = read_u32_le(&header[22..26]);
        let width = to_usize(read_u32_le(&header[26..30]), "SER width")?;
        let height = to_usize(read_u32_le(&header[30..34]), "SER height")?;
        let depth_raw = read_u32_le(&header[34..38]);
        let frame_count = to_usize(read_u32_le(&header[38..42]), "SER frame count")?;

        if endian_flag > 1 || width == 0 || height == 0 || frame_count == 0 {
            return Err(CoreError::invalid_data(
                "SER endian flag, dimensions, or frame count is invalid",
            ));
        }
        if !(1..=16).contains(&depth_raw) {
            return Err(CoreError::invalid_data("SER pixel depth must be in 1..=16"));
        }
        let pixel_depth = depth_raw as u8;
        let color = SerColor::from_id(color_id)?;
        let channels = color.channels();
        let bytes_per_sample = if pixel_depth <= 8 { 1 } else { 2 };
        let bytes_per_frame = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(channels))
            .and_then(|samples| samples.checked_mul(bytes_per_sample))
            .ok_or_else(|| CoreError::invalid_data("SER frame size overflows usize"))?;
        let expected_data_end = SER_HEADER_SIZE
            .checked_add(
                u64::try_from(bytes_per_frame)
                    .map_err(|_| CoreError::invalid_data("SER frame size exceeds u64"))?
                    .checked_mul(
                        u64::try_from(frame_count)
                            .map_err(|_| CoreError::invalid_data("SER frame count exceeds u64"))?,
                    )
                    .ok_or_else(|| CoreError::invalid_data("SER data size overflows u64"))?,
            )
            .ok_or_else(|| CoreError::invalid_data("SER file size overflows u64"))?;
        let trailer_end = expected_data_end
            .checked_add(
                u64::try_from(frame_count)
                    .map_err(|_| CoreError::invalid_data("SER frame count exceeds u64"))?
                    .checked_mul(8)
                    .ok_or_else(|| CoreError::invalid_data("SER timestamp size overflows u64"))?,
            )
            .ok_or_else(|| CoreError::invalid_data("SER file size overflows u64"))?;
        let file_size = fs::metadata(path)?.len();
        if file_size < expected_data_end {
            return Err(CoreError::invalid_data("SER pixel data is truncated"));
        }
        let has_timestamps = file_size >= trailer_end;
        let raw_max = (1_u32 << pixel_depth) - 1;

        Ok(Self {
            info: SerInfo {
                path: path.to_path_buf(),
                version,
                width,
                height,
                pixel_depth,
                color_id,
                color,
                little_endian: endian_flag == 0,
                frame_count,
                has_timestamps,
                expected_data_end,
                raw_max,
            },
            timestamps: Mutex::new(None),
        })
    }

    pub fn info(&self) -> &SerInfo {
        &self.info
    }

    pub fn len(&self) -> usize {
        self.info.frame_count
    }

    pub fn is_empty(&self) -> bool {
        self.info.frame_count == 0
    }

    pub fn read_frame(
        &self,
        index: usize,
        top_down_rows: Option<Range<usize>>,
    ) -> CoreResult<FrameRead> {
        if index >= self.info.frame_count {
            return Err(CoreError::invalid_data(format!(
                "SER frame index {index} is outside 0..{}",
                self.info.frame_count
            )));
        }
        let rows = top_down_rows.unwrap_or(0..self.info.height);
        if rows.start > rows.end || rows.end > self.info.height {
            return Err(CoreError::invalid_data(format!(
                "SER row band {}..{} is outside height {}",
                rows.start, rows.end, self.info.height
            )));
        }

        let row_count = rows.end - rows.start;
        let sample_count = self
            .info
            .width
            .checked_mul(row_count)
            .and_then(|pixels| pixels.checked_mul(self.info.color.channels()))
            .ok_or_else(|| CoreError::invalid_data("SER row band size overflows usize"))?;
        let byte_count = sample_count
            .checked_mul(self.info.bytes_per_sample())
            .ok_or_else(|| CoreError::invalid_data("SER row band byte size overflows usize"))?;
        let frame_offset = SER_HEADER_SIZE
            .checked_add(
                u64::try_from(index)
                    .map_err(|_| CoreError::invalid_data("SER frame index exceeds u64"))?
                    .checked_mul(
                        u64::try_from(self.info.bytes_per_frame())
                            .map_err(|_| CoreError::invalid_data("SER frame size exceeds u64"))?,
                    )
                    .ok_or_else(|| CoreError::invalid_data("SER frame offset overflows u64"))?,
            )
            .and_then(|offset| {
                u64::try_from(rows.start).ok().and_then(|row| {
                    row.checked_mul(u64::try_from(self.info.width).ok()?)
                        .and_then(|pixels| {
                            pixels.checked_mul(u64::try_from(self.info.color.channels()).ok()?)
                        })
                        .and_then(|samples| {
                            samples.checked_mul(u64::try_from(self.info.bytes_per_sample()).ok()?)
                        })
                        .and_then(|bytes| offset.checked_add(bytes))
                })
            })
            .ok_or_else(|| CoreError::invalid_data("SER frame offset overflows u64"))?;

        let mut file = File::open(&self.info.path)?;
        file.seek(SeekFrom::Start(frame_offset))?;
        let mut bytes = vec![0_u8; byte_count];
        file.read_exact(&mut bytes)?;

        let image = if self.info.bytes_per_sample() == 1 {
            if self.info.color.channels() == 1 {
                RawImage::mono8(self.info.width, row_count, bytes)?
            } else {
                RawImage::rgb8(self.info.width, row_count, bytes)?
            }
        } else {
            let samples = decode_u16_samples(&bytes, self.info.little_endian);
            if self.info.color.channels() == 1 {
                RawImage::mono16(self.info.width, row_count, samples)?
            } else {
                RawImage::rgb16(self.info.width, row_count, samples)?
            }
        };

        let timestamp_sec = if self.info.has_timestamps {
            Some(self.timestamps()?[index])
        } else {
            None
        };
        Ok(FrameRead {
            image,
            timestamp_sec,
        })
    }

    /// Return frame times relative to frame 0.
    ///
    /// SER trailers are always little-endian 100 ns ticks. Files without a
    /// trailer use the original core fallback of 30 frames per second.
    pub fn timestamps(&self) -> CoreResult<Arc<[f64]>> {
        let mut guard = self
            .timestamps
            .lock()
            .map_err(|_| CoreError::invalid_data("SER timestamp cache lock is poisoned"))?;
        if let Some(timestamps) = guard.as_ref() {
            return Ok(Arc::clone(timestamps));
        }

        let values = if !self.info.has_timestamps {
            (0..self.info.frame_count)
                .map(|index| index as f64 / 30.0)
                .collect::<Vec<_>>()
        } else {
            let timestamp_offset = self
                .info
                .expected_data_end
                .checked_add(0)
                .ok_or_else(|| CoreError::invalid_data("SER timestamp offset overflows u64"))?;
            let mut file = File::open(&self.info.path)?;
            file.seek(SeekFrom::Start(timestamp_offset))?;
            let mut bytes = vec![0_u8; self.info.frame_count.saturating_mul(8)];
            file.read_exact(&mut bytes)?;
            let mut ticks = Vec::with_capacity(self.info.frame_count);
            for chunk in bytes.as_chunks::<8>().0 {
                ticks.push(i64::from_le_bytes(*chunk));
            }
            let base = ticks[0];
            ticks
                .into_iter()
                .map(|tick| (tick - base) as f64 * 1e-7)
                .collect::<Vec<_>>()
        };
        let values: Arc<[f64]> = values.into();
        *guard = Some(Arc::clone(&values));
        Ok(values)
    }
}

fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("4-byte header field"))
}

fn to_usize(value: u32, field: &str) -> CoreResult<usize> {
    usize::try_from(value).map_err(|_| CoreError::invalid_data(format!("{field} exceeds usize")))
}

fn decode_u16_samples(bytes: &[u8], little_endian: bool) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            if little_endian {
                u16::from_le_bytes(*pair)
            } else {
                u16::from_be_bytes(*pair)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::Path;

    use tempfile::tempdir;

    use super::{SER_HEADER_SIZE, SerColor, SerReader};
    use crate::{BayerPattern, RawImage};

    struct SerFixture<'a> {
        width: u32,
        height: u32,
        depth: u32,
        color_id: u32,
        little_endian: bool,
        timestamps: Option<&'a [i64]>,
    }

    fn write_u32_le(header: &mut [u8], offset: usize, value: u32) {
        header[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn write_ser(path: &Path, fixture: &SerFixture<'_>, frames: &[Vec<u16>]) {
        let mut bytes = vec![0_u8; SER_HEADER_SIZE as usize];
        bytes[..14].copy_from_slice(b"LUCAM-RECORDER");
        write_u32_le(&mut bytes, 14, 0);
        write_u32_le(&mut bytes, 18, fixture.color_id);
        write_u32_le(&mut bytes, 22, u32::from(!fixture.little_endian));
        write_u32_le(&mut bytes, 26, fixture.width);
        write_u32_le(&mut bytes, 30, fixture.height);
        write_u32_le(&mut bytes, 34, fixture.depth);
        write_u32_le(&mut bytes, 38, frames.len() as u32);

        for frame in frames {
            assert_eq!(
                frame.len(),
                fixture.width as usize * fixture.height as usize
            );
            for sample in frame {
                bytes.extend_from_slice(&if fixture.little_endian {
                    sample.to_le_bytes()
                } else {
                    sample.to_be_bytes()
                });
            }
        }
        if let Some(timestamps) = fixture.timestamps {
            for tick in timestamps {
                bytes.extend_from_slice(&tick.to_le_bytes());
            }
        }
        let mut file = fs::File::create(path).expect("create SER");
        file.write_all(&bytes).expect("write SER");
    }

    #[test]
    fn reads_pixel_endian_flags_and_little_endian_timestamps() {
        let temporary = tempdir().expect("temp dir");
        let frames = vec![
            vec![0x1234, 0xabcd, 0x01fe, 0xf000],
            vec![0x0067, 0xbe22, 0xdead, 0x00f0],
        ];
        let ticks = [639311780966234624_i64, 639311780966324992_i64];

        for little_endian in [true, false] {
            let path = temporary.path().join(format!("camera-{little_endian}.ser"));
            write_ser(
                &path,
                &SerFixture {
                    width: 2,
                    height: 2,
                    depth: 16,
                    color_id: 9,
                    little_endian,
                    timestamps: Some(&ticks),
                },
                &frames,
            );
            let reader = SerReader::open(&path).expect("open SER");
            assert_eq!(reader.info().color, SerColor::Bayer(BayerPattern::Grbg));
            assert_eq!(reader.info().little_endian, little_endian);
            let first = reader.read_frame(0, None).expect("read first frame");
            assert_eq!(first.timestamp_sec, Some(0.0));
            assert_eq!(
                first.image,
                RawImage::mono16(2, 2, frames[0].clone()).expect("typed image")
            );
            let second = reader
                .read_frame(1, Some(1..2))
                .expect("read second row band");
            assert_eq!(second.image.u16_data().expect("u16"), &[0xdead, 0x00f0]);
            assert!((second.timestamp_sec.expect("timestamp") - 0.0090368).abs() < 1e-12);
        }
    }

    #[test]
    fn no_trailer_uses_declared_depth_and_thirty_fps_fallback() {
        let temporary = tempdir().expect("temp dir");
        let path = temporary.path().join("mono12.ser");
        write_ser(
            &path,
            &SerFixture {
                width: 2,
                height: 2,
                depth: 12,
                color_id: 0,
                little_endian: true,
                timestamps: None,
            },
            &[vec![17, 4095, 1024, 0], vec![15, 1, 999, 2]],
        );
        let reader = SerReader::open(&path).expect("open SER");
        assert_eq!(reader.info().raw_max, 4095);
        assert_eq!(reader.info().color, SerColor::Mono);
        assert_eq!(
            reader.read_frame(0, None).expect("frame").timestamp_sec,
            None
        );
        let timestamps = reader.timestamps().expect("timestamps");
        assert_eq!(&*timestamps, &[0.0, 1.0 / 30.0]);
    }
}
