use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use core_rs::{
    BayerPattern, CoreError, CoreResult, DrizzleKernel, DrizzleOptions, ExtractOptions,
    FrameSequence, KeepRecommendationOptions, KernelKind, KernelRecommendationOptions, TargetMode,
    align_and_score, estimate_field_rotation, extract_sequence, recommend_drizzle_params,
    recommend_keep_pct, run_drizzle,
};
use serde_json::json;

fn main() -> CoreResult<()> {
    let source = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| CoreError::invalid_data("usage: run_pipeline <source> <output-dir>"))?;
    let output = std::env::args_os()
        .nth(2)
        .map(PathBuf::from)
        .ok_or_else(|| CoreError::invalid_data("missing output directory"))?;
    fs::create_dir_all(&output)?;
    let sequence = FrameSequence::open(source)?;
    let started = Instant::now();
    let extract_started = Instant::now();
    let dataset = extract_sequence(
        &sequence,
        ExtractOptions {
            mode: TargetMode::Planet,
            is_color: true,
            bayer_pattern: BayerPattern::Rggb,
            crop_size: 128,
            progress_cb: None,
            cancel_flag: None,
        },
    )?;
    let extract_sec = extract_started.elapsed().as_secs_f64();
    let align_started = Instant::now();
    let alignment = align_and_score(&dataset, 0, None, None)?;
    let align_sec = align_started.elapsed().as_secs_f64();
    let derotation_started = Instant::now();
    let derot =
        estimate_field_rotation(&dataset, &alignment, true, BayerPattern::Rggb, None, None)?;
    let derotation_sec = derotation_started.elapsed().as_secs_f64();
    let rate = if derot.usable {
        derot.rate_deg_per_min
    } else {
        0.0
    };
    let scale = 2.0;
    let out_hw = [dataset.crop_h * 2, dataset.crop_w * 2];
    let keep_started = Instant::now();
    let keep = recommend_keep_pct(
        &dataset,
        &alignment,
        true,
        BayerPattern::Rggb,
        &KeepRecommendationOptions {
            scale,
            preferred_kernel: KernelKind::Gaussian,
            use_quality_weights: false,
            use_rgb_align: true,
            derot_rate_deg_per_min: rate,
            epoch_offset_deg: 0.0,
            out_hw: Some(out_hw),
            progress: None,
            cancel_flag: None,
        },
    )?;
    let keep_sec = keep_started.elapsed().as_secs_f64();
    let selection_started = Instant::now();
    let included = dataset
        .included
        .iter()
        .enumerate()
        .filter_map(|(index, included)| included.then_some(index))
        .collect::<Vec<_>>();
    let keep_count = ((included.len() as f64 * f64::from(keep.keep_pct) / 100.0).round_ties_even()
        as usize)
        .max(1);
    let mut ranked = included.clone();
    ranked.sort_by(|left, right| {
        alignment.quality_score[*left]
            .total_cmp(&alignment.quality_score[*right])
            .then_with(|| left.cmp(right))
    });
    let mut selected = ranked[ranked.len() - keep_count..].to_vec();
    selected.sort_unstable();
    let selection_sec = selection_started.elapsed().as_secs_f64();
    let kernel_started = Instant::now();
    let kernel = recommend_drizzle_params(
        &alignment.shifts_xy,
        &selected,
        true,
        &KernelRecommendationOptions {
            scale,
            preferred_kernel: KernelKind::Gaussian,
            prefer_sharpness: false,
            prefer_transit_sharpness: false,
            quality_scores: None,
        },
    )?;
    let kernel_sec = kernel_started.elapsed().as_secs_f64();
    let projection_started = Instant::now();
    let result = run_drizzle(
        &dataset,
        &alignment,
        &selected,
        &DrizzleOptions {
            scale,
            out_size: out_hw[0].max(out_hw[1]),
            out_hw: Some((out_hw[0], out_hw[1])),
            kernel: match kernel.kernel {
                KernelKind::Gaussian => DrizzleKernel::Gaussian,
                KernelKind::Square => DrizzleKernel::Square,
            },
            param: kernel.param,
            use_flux_norm: true,
            use_quality_weights: false,
            use_rgb_align: true,
            derot_rate_deg_per_min: rate,
            epoch_offset_deg: 0.0,
            keep_frac: Some(f64::from(keep.keep_pct) / 100.0),
            preserve_transit_detail: false,
            smooth_transit_chroma: false,
            progress_cb: None,
            cancel_flag: None,
        },
    )?;
    let projection_sec = projection_started.elapsed().as_secs_f64();
    write_array(output.join("image_0to1.f32"), &result.image_0to1)?;
    write_array(output.join("weight_map.f32"), &result.weight_map)?;
    write_f64(
        output.join("alignment_shifts.f64"),
        &alignment
            .shifts_xy
            .iter()
            .flat_map(|point| point.iter().copied())
            .collect::<Vec<_>>(),
    )?;
    write_f64(
        output.join("alignment_quality.f64"),
        &alignment.quality_score,
    )?;
    let reference = alignment.reference_model.as_standard_layout();
    let mut reference_file = File::create(output.join("alignment_reference.f32"))?;
    for value in reference.iter() {
        reference_file.write_all(&(*value as f32).to_le_bytes())?;
    }
    fs::write(
        output.join("selected_indices.txt"),
        selected
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    let shape = result.image_0to1.shape();
    let meta = json!({
        "extract_sec": extract_sec,
        "align_sec": align_sec,
        "stage_sec": {
            "derotation": derotation_sec,
            "keep_recommendation": keep_sec,
            "frame_selection": selection_sec,
            "kernel_recommendation": kernel_sec,
            "projection": projection_sec,
        },
        "total_sec": started.elapsed().as_secs_f64(),
        "derotation": {
            "rate_deg_per_min": derot.rate_deg_per_min,
            "total_deg": derot.total_deg,
            "duration_sec": derot.duration_sec,
            "correlation": derot.correlation,
            "usable": derot.usable,
            "method": derot.method,
        },
        "keep": {
            "pct": keep.keep_pct,
            "frames": keep.est_frames,
            "param": keep.est_param,
            "reason": keep.reason,
        },
        "kernel": {
            "kernel": kernel.kernel.as_str(),
            "param": kernel.param,
            "cv": kernel.est_cv,
            "min_rel_weight": kernel.min_rel_weight,
            "reason": kernel.reason,
        },
        "result": {
            "shape": shape,
            "used_frames": result.used_frames,
            "scale": result.scale,
            "out_h": result.out_h,
            "out_w": result.out_w,
            "kernel": result.kernel.as_str(),
            "param": result.param,
            "is_color": result.is_color,
            "fwhm": result.est_fwhm_px,
            "fwhm_method": result.est_fwhm_method,
            "fwhm_detail": result.est_fwhm_detail,
            "keep_pct": result.keep_pct,
            "alignment_reference_shape": alignment.reference_model.shape(),
        }
    });
    fs::write(
        output.join("meta.json"),
        serde_json::to_vec_pretty(&meta)
            .map_err(|error| CoreError::invalid_data(error.to_string()))?,
    )?;
    println!("{}", serde_json::to_string_pretty(&meta).expect("JSON"));
    Ok(())
}

fn write_array(path: PathBuf, array: &ndarray::ArrayD<f32>) -> CoreResult<()> {
    let standard = array.as_standard_layout();
    let mut file = File::create(path)?;
    for value in standard.iter() {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn write_f64(path: PathBuf, values: &[f64]) -> CoreResult<()> {
    let mut file = File::create(path)?;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}
