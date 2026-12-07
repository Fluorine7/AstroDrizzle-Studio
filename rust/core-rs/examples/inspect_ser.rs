use std::path::PathBuf;
use std::time::Instant;

use core_rs::{BayerPattern, CoreError, CoreResult, RawImage, SerReader};
use serde_json::json;
use sha2::{Digest, Sha256};

fn main() -> CoreResult<()> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| CoreError::invalid_data("usage: inspect_ser <path.ser>"))?;
    let started = Instant::now();
    let reader = SerReader::open(&path)?;
    let info = reader.info();
    let timestamps = reader.timestamps()?;
    let indices = sample_indices(info.frame_count);
    let rows = 800..808.min(info.height);
    let mut samples = Vec::with_capacity(indices.len());
    for index in indices {
        let frame = reader.read_frame(index, None)?;
        let full = summarize_image(&frame.image);
        let band = frame.image.row_band(rows.clone())?;
        let band_summary = summarize_image(&band);
        samples.push(json!({
            "index": index,
            "row_band": [rows.start, rows.end],
            "full_image": {
                "width": full.width,
                "height": full.height,
                "sum": full.sum,
                "min": full.min,
                "max": full.max,
                "sha256": full.sha256,
            },
            "row_band_summary": {
                "sum": band_summary.sum,
                "min": band_summary.min,
                "max": band_summary.max,
                "sha256": band_summary.sha256,
            },
            "first_values": sample_first_values(&band),
            "center_values": sample_center_values(&band),
            "timestamp_sec": frame.timestamp_sec,
        }));
    }

    let timestamp_samples = indices_at(info.frame_count)
        .into_iter()
        .map(|index| json!({"index": index, "value": timestamps[index]}))
        .collect::<Vec<_>>();
    let output = json!({
        "path": info.path,
        "version": info.version,
        "width": info.width,
        "height": info.height,
        "pixel_depth": info.pixel_depth,
        "color_id": info.color_id,
        "bayer": info.color.detected_bayer().map(BayerPattern::as_str),
        "little_endian": info.little_endian,
        "frame_count": info.frame_count,
        "has_timestamps": info.has_timestamps,
        "raw_max": info.raw_max,
        "samples": samples,
        "timestamp_samples": timestamp_samples,
    });
    let processing_seconds = started.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::to_string_pretty(&output)
            .map_err(|error| CoreError::invalid_data(error.to_string()))?
    );
    eprintln!("PROCESSING_SECONDS={processing_seconds:.9}");
    Ok(())
}

fn sample_indices(frame_count: usize) -> Vec<usize> {
    if frame_count == 0 {
        return Vec::new();
    }
    indices_at(frame_count)
        .into_iter()
        .map(|index| index.min(frame_count - 1))
        .collect()
}

fn indices_at(frame_count: usize) -> Vec<usize> {
    if frame_count == 0 {
        return Vec::new();
    }
    [
        0,
        frame_count / 4,
        frame_count / 2,
        frame_count * 3 / 4,
        frame_count - 1,
    ]
    .into_iter()
    .collect()
}

struct ImageSummary {
    width: usize,
    height: usize,
    sum: u128,
    min: u64,
    max: u64,
    sha256: String,
}

fn summarize_image(image: &RawImage) -> ImageSummary {
    let mut hasher = Sha256::new();
    let (sum, min, max) = match image {
        RawImage::Mono8 { data, .. } | RawImage::Rgb8 { data, .. } => {
            hasher.update(data);
            (
                data.iter().map(|value| u128::from(*value)).sum(),
                data.iter().copied().min().map_or(0, u64::from),
                data.iter().copied().max().map_or(0, u64::from),
            )
        }
        RawImage::Mono16 { data, .. } | RawImage::Rgb16 { data, .. } => {
            for value in data {
                hasher.update(value.to_le_bytes());
            }
            (
                data.iter().map(|value| u128::from(*value)).sum(),
                data.iter().copied().min().map_or(0, u64::from),
                data.iter().copied().max().map_or(0, u64::from),
            )
        }
        RawImage::MonoF32 { data, .. } => {
            for value in data {
                hasher.update(value.to_le_bytes());
            }
            (
                data.iter().map(|value| u128::from(value.to_bits())).sum(),
                0,
                0,
            )
        }
        RawImage::MonoF64 { data, .. } => {
            for value in data {
                hasher.update(value.to_le_bytes());
            }
            (
                data.iter().map(|value| u128::from(value.to_bits())).sum(),
                0,
                0,
            )
        }
    };
    ImageSummary {
        width: image.width(),
        height: image.height(),
        sum,
        min,
        max,
        sha256: format!("{:x}", hasher.finalize()),
    }
}

fn sample_first_values(image: &RawImage) -> Vec<u64> {
    match image {
        RawImage::Mono8 { data, .. } | RawImage::Rgb8 { data, .. } => {
            data.iter().copied().take(16).map(u64::from).collect()
        }
        RawImage::Mono16 { data, .. } | RawImage::Rgb16 { data, .. } => {
            data.iter().copied().take(16).map(u64::from).collect()
        }
        RawImage::MonoF32 { data, .. } => data
            .iter()
            .copied()
            .take(16)
            .map(|value| u64::from(value.to_bits()))
            .collect(),
        RawImage::MonoF64 { data, .. } => data.iter().copied().take(16).map(f64::to_bits).collect(),
    }
}

fn sample_center_values(image: &RawImage) -> Vec<u64> {
    let width = image.width();
    let height = image.height();
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut output = Vec::with_capacity(16);
    match image {
        RawImage::Mono8 { data, .. } | RawImage::Rgb8 { data, .. } => {
            for dy in 0..4 {
                for dx in 0..4 {
                    output.push(u64::from(data[(height / 2 + dy) * width + width / 2 + dx]));
                }
            }
        }
        RawImage::Mono16 { data, .. } | RawImage::Rgb16 { data, .. } => {
            for dy in 0..4 {
                for dx in 0..4 {
                    output.push(u64::from(data[(height / 2 + dy) * width + width / 2 + dx]));
                }
            }
        }
        RawImage::MonoF32 { data, .. } => {
            for dy in 0..4 {
                for dx in 0..4 {
                    output.push(u64::from(
                        data[(height / 2 + dy) * width + width / 2 + dx].to_bits(),
                    ));
                }
            }
        }
        RawImage::MonoF64 { data, .. } => {
            for dy in 0..4 {
                for dx in 0..4 {
                    output.push(data[(height / 2 + dy) * width + width / 2 + dx].to_bits());
                }
            }
        }
    }
    output
}
