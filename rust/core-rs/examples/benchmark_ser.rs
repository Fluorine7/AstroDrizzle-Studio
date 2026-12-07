use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use core_rs::{CoreError, CoreResult, RawImage, SerReader};

fn main() -> CoreResult<()> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| CoreError::invalid_data("usage: benchmark_ser <path.ser>"))?;
    let started = Instant::now();
    let reader = SerReader::open(&path)?;
    let info = reader.info();
    let indices = [
        0,
        info.frame_count / 4,
        info.frame_count / 2,
        info.frame_count * 3 / 4,
        info.frame_count - 1,
    ];
    let rows = 800..808.min(info.height);
    let mut checksum = 0_u128;
    let mut extrema = (u64::MAX, 0_u64);
    for index in indices {
        let frame = reader.read_frame(index, None)?;
        let (sum, minimum, maximum) = summarize(&frame.image);
        checksum = checksum.wrapping_add(sum);
        extrema.0 = extrema.0.min(minimum);
        extrema.1 = extrema.1.max(maximum);
        let band = frame.image.row_band(rows.clone())?;
        let (band_sum, _, _) = summarize(&band);
        checksum = checksum.wrapping_add(band_sum);
    }
    let timestamps = reader.timestamps()?;
    checksum = checksum.wrapping_add(
        black_box(timestamps[0]).to_bits() as u128
            + black_box(timestamps[info.frame_count - 1]).to_bits() as u128,
    );
    black_box((checksum, extrema));
    eprintln!("PROCESSING_SECONDS={:.9}", started.elapsed().as_secs_f64());
    Ok(())
}

fn summarize(image: &RawImage) -> (u128, u64, u64) {
    match image {
        RawImage::Mono8 { data, .. } | RawImage::Rgb8 { data, .. } => (
            data.iter().map(|value| u128::from(*value)).sum(),
            data.iter().copied().min().map_or(0, u64::from),
            data.iter().copied().max().map_or(0, u64::from),
        ),
        RawImage::Mono16 { data, .. } | RawImage::Rgb16 { data, .. } => (
            data.iter().map(|value| u128::from(*value)).sum(),
            data.iter().copied().min().map_or(0, u64::from),
            data.iter().copied().max().map_or(0, u64::from),
        ),
        RawImage::MonoF32 { data, .. } => (
            data.iter().map(|value| u128::from(value.to_bits())).sum(),
            0,
            0,
        ),
        RawImage::MonoF64 { data, .. } => (
            data.iter().map(|value| u128::from(value.to_bits())).sum(),
            0,
            0,
        ),
    }
}
