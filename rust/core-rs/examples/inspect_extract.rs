use std::path::PathBuf;
use std::time::Instant;

use core_rs::{
    BayerPattern, CoreError, CoreResult, ExtractOptions, FrameSequence, MonoStack, TargetMode,
    extract_sequence,
};
use serde_json::json;
use sha2::{Digest, Sha256};

fn main() -> CoreResult<()> {
    let mut arguments = std::env::args_os().skip(1);
    let path = arguments.next().map(PathBuf::from).ok_or_else(|| {
        CoreError::invalid_data("usage: inspect_extract <path> <mode> <color> <pattern> <crop>")
    })?;
    let mode: TargetMode = arguments
        .next()
        .and_then(|value| value.into_string().ok())
        .unwrap_or_else(|| "planet".to_string())
        .parse()?;
    let is_color = arguments
        .next()
        .and_then(|value| value.into_string().ok())
        .is_none_or(|value| value != "mono");
    let pattern: BayerPattern = arguments
        .next()
        .and_then(|value| value.into_string().ok())
        .unwrap_or_else(|| "RGGB".to_string())
        .parse()?;
    let crop_size = arguments
        .next()
        .and_then(|value| value.into_string().ok())
        .and_then(|value| value.parse().ok())
        .unwrap_or(-2);
    let sequence = FrameSequence::open(path)?;
    let started = Instant::now();
    let dataset = extract_sequence(
        &sequence,
        ExtractOptions {
            mode,
            is_color,
            bayer_pattern: pattern,
            crop_size,
            progress_cb: None,
            cancel_flag: None,
        },
    )?;
    let elapsed = started.elapsed().as_secs_f64();
    let MonoStack::F32(crops) = &dataset.crops;
    let mut crops_hasher = Sha256::new();
    for frame in 0..crops.frames() {
        for value in crops.frame(frame)?.iter() {
            crops_hasher.update(value.to_le_bytes());
        }
    }
    let rgb_hasher = dataset.rgb_crops.as_ref().map(|rgb| {
        let mut hasher = Sha256::new();
        for frame in 0..rgb.shape()[0] {
            for channel in 0..3 {
                for value in rgb
                    .channel_view(frame, channel)
                    .expect("RGB channel")
                    .iter()
                {
                    hasher.update(value.to_le_bytes());
                }
            }
        }
        format!("{:x}", hasher.finalize())
    });
    let origins = dataset
        .origins
        .iter()
        .flat_map(|value| value.iter().flat_map(|component| component.to_le_bytes()))
        .collect::<Vec<_>>();
    let centroids = dataset
        .centroids
        .iter()
        .flat_map(|value| value.iter().flat_map(|component| component.to_le_bytes()))
        .collect::<Vec<_>>();
    let timestamps = dataset
        .timestamps_sec
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let output = json!({
        "mode": dataset.mode.as_str(),
        "is_color": dataset.is_color,
        "bayer": dataset.bayer_pattern.as_str(),
        "frames": dataset.len(),
        "included": dataset.included.iter().filter(|value| **value).count(),
        "included_indices": dataset.included.iter().enumerate().filter_map(|(index, included)| included.then_some(index)).collect::<Vec<_>>(),
        "origins": dataset.origins,
        "centroids": dataset.centroids,
        "timestamps": dataset.timestamps_sec,
        "fluxes": dataset.fluxes,
        "peaks": dataset.peaks,
        "sharp_raw": dataset.sharp_raw,
        "sharp_norm": dataset.sharp_norm,
        "lap_norm": dataset.lap_norm,
        "crop_h": dataset.crop_h,
        "crop_w": dataset.crop_w,
        "origins_sha256": digest(&origins),
        "centroids_sha256": digest(&centroids),
        "timestamps_sha256": digest(&timestamps),
        "crops_sha256": format!("{:x}", crops_hasher.finalize()),
        "rgb_crops_sha256": rgb_hasher,
        "fluxes_median": median(&dataset.fluxes),
        "peaks_median": median(&dataset.peaks),
        "sharp_raw_median": median(&dataset.sharp_raw),
        "sharp_norm_median": median(&dataset.sharp_norm),
        "lap_norm_median": median(&dataset.lap_norm),
        "elapsed_sec": elapsed,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&output)
            .map_err(|error| CoreError::invalid_data(error.to_string()))?
    );
    Ok(())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn median(values: &[f64]) -> f64 {
    core_rs::numeric::median(values)
}
