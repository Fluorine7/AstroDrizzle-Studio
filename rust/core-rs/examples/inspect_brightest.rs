use std::path::PathBuf;

use core_rs::{CoreError, CoreResult, FrameSequence, brightest_binned_pixel, raw_plane_f64};

fn main() -> CoreResult<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| CoreError::invalid_data("usage: inspect_brightest <ser> <frame>"))?,
    );
    let index = std::env::args()
        .nth(2)
        .ok_or_else(|| CoreError::invalid_data("missing frame index"))?
        .parse::<usize>()
        .map_err(|_| CoreError::invalid_data("invalid frame index"))?;
    let sequence = FrameSequence::open(path)?;
    let info = sequence.info();
    let image = sequence.read_frame(index, None)?.image;
    let plane = raw_plane_f64(&image, info.is_rgb.then_some(1))?;
    let brightest = brightest_binned_pixel(plane.view(), &[], 0, 0)?;
    println!(
        "brightest_y={} brightest_x={} min={} max={} sum={:.3}",
        brightest.0,
        brightest.1,
        plane.iter().copied().fold(f64::INFINITY, f64::min),
        plane.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        plane.sum()
    );
    Ok(())
}
