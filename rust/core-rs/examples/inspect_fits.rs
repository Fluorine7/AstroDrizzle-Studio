use std::path::PathBuf;

use core_rs::{
    CoreError, CoreResult, FitsPixels, FloatImage, parse_fits_header, read_fits_frame_topdown,
    write_fits_float32,
};
use ndarray::Array2;
use serde_json::json;

fn main() -> CoreResult<()> {
    let command = std::env::args().nth(1).unwrap_or_default();
    let path = std::env::args_os()
        .nth(2)
        .map(PathBuf::from)
        .ok_or_else(|| {
            CoreError::invalid_data("usage: inspect_fits <inspect|write-sample> <path>")
        })?;
    match command.as_str() {
        "inspect" => inspect(&path),
        "write-sample" => write_sample(&path),
        _ => Err(CoreError::invalid_data(
            "usage: inspect_fits <inspect|write-sample> <path>",
        )),
    }
}

fn inspect(path: &PathBuf) -> CoreResult<()> {
    let (header, _) = parse_fits_header(path)?;
    let frame = read_fits_frame_topdown(path, None)?;
    let pixels = match frame.pixels {
        FitsPixels::U8(values) => values.into_iter().map(f64::from).collect::<Vec<_>>(),
        FitsPixels::U16(values) => values.into_iter().map(f64::from).collect::<Vec<_>>(),
        FitsPixels::I16(values) => values.into_iter().map(f64::from).collect::<Vec<_>>(),
        FitsPixels::I32(values) => values.into_iter().map(f64::from).collect::<Vec<_>>(),
        FitsPixels::F32(values) => values.into_iter().map(f64::from).collect::<Vec<_>>(),
        FitsPixels::F64(values) => values,
    };
    let mut selected_header = serde_json::Map::new();
    for key in [
        "SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "ROWORDER", "DATAMIN", "DATAMAX",
    ] {
        if let Some(value) = header.get(key) {
            selected_header.insert(key.to_string(), json!(value));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "width": frame.width,
            "height": frame.height,
            "header": selected_header,
            "pixels": pixels,
        }))
        .map_err(|error| CoreError::invalid_data(error.to_string()))?
    );
    Ok(())
}

fn write_sample(path: &PathBuf) -> CoreResult<()> {
    let image = Array2::from_shape_vec((2, 3), vec![0.125_f32, 0.25, 0.375, 0.5, 0.625, 0.75])
        .map_err(|error| CoreError::invalid_data(error.to_string()))?;
    write_fits_float32(path, FloatImage::Mono(image.view()), &[])?;
    Ok(())
}
