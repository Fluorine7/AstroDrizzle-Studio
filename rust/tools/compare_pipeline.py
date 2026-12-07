"""Compare the full compact Rust and Python baseline pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

RUST_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RUST_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RUST_ROOT / "tools"))

from compare_extract import extract_subset
from core.derotation import estimate_field_rotation
from core.drizzle import (
    recommend_drizzle_params,
    recommend_keep_pct,
    run_drizzle,
)
from core.extractor import extract_sequence
from core.io_formats import FrameSequence
from core.registration import align_and_score


def python_pipeline(
    source: Path,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    started = time.perf_counter()
    sequence = FrameSequence(str(source))
    dataset = extract_sequence(sequence, "planet", True, "RGGB", 128)
    try:
        extract_sec = time.perf_counter() - started
        align_started = time.perf_counter()
        alignment = align_and_score(dataset, True, "RGGB")
        align_sec = time.perf_counter() - align_started
        derotation_started = time.perf_counter()
        estimate = estimate_field_rotation(dataset, alignment, True, "RGGB")
        derotation_sec = time.perf_counter() - derotation_started
        rate = estimate.rate_deg_per_min if estimate.usable else 0.0
        scale = 2.0
        out_hw = (dataset.crop_h * 2, dataset.crop_w * 2)
        keep_started = time.perf_counter()
        keep = recommend_keep_pct(
            dataset,
            alignment,
            True,
            "RGGB",
            scale=scale,
            preferred_kernel="gaussian",
            use_quality_weights=False,
            use_rgb_align=True,
            derot_rate_deg_per_min=rate,
            out_hw=out_hw,
        )
        keep_sec = time.perf_counter() - keep_started
        selection_started = time.perf_counter()
        included = np.flatnonzero(dataset.included)
        keep_count = max(1, int(round(len(included) * keep.keep_pct / 100.0)))
        order = included[np.argsort(alignment.quality_score[included])]
        selected = np.sort(order[-keep_count:])
        selection_sec = time.perf_counter() - selection_started
        kernel_started = time.perf_counter()
        kernel = recommend_drizzle_params(
            alignment.shifts_xy,
            selected,
            True,
            scale,
            "gaussian",
        )
        kernel_sec = time.perf_counter() - kernel_started
        projection_started = time.perf_counter()
        result = run_drizzle(
            dataset,
            alignment,
            selected,
            True,
            "RGGB",
            scale=scale,
            out_size=max(out_hw),
            out_hw=out_hw,
            kernel=kernel.kernel,
            param=kernel.param,
            use_flux_norm=True,
            use_quality_weights=False,
            use_rgb_align=True,
            derot_rate_deg_per_min=rate,
            keep_frac=keep.keep_pct / 100.0,
        )
        projection_sec = time.perf_counter() - projection_started
        timings = {
            "extract": extract_sec,
            "align": align_sec,
            "derotation": derotation_sec,
            "keep_recommendation": keep_sec,
            "frame_selection": selection_sec,
            "kernel_recommendation": kernel_sec,
            "projection": projection_sec,
            "total": time.perf_counter() - started,
        }
        return result, np.asarray(selected), keep, kernel, estimate, alignment, timings
    finally:
        dataset.close()
        sequence.close()


def read_array(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    data = np.fromfile(path, dtype="<f4")
    return data.reshape(shape)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ser", type=Path)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--skip-build", action="store_true")
    arguments = parser.parse_args()
    if not arguments.skip_build:
        subprocess.run(
            ["cargo", "build", "--release", "-p", "core-rs", "--example", "run_pipeline"],
            cwd=RUST_ROOT,
            check=True,
        )
    executable = RUST_ROOT / "target/release/examples/run_pipeline.exe"
    with tempfile.TemporaryDirectory(prefix="astrodrizzle-pipeline-") as folder:
        folder_path = Path(folder)
        subset = folder_path / "subset.ser"
        extract_subset(arguments.ser, subset, arguments.frames, True)
        (
            expected,
            expected_selected,
            expected_keep,
            expected_kernel,
            expected_derot,
            expected_alignment,
            python_timings,
        ) = python_pipeline(subset)
        rust_output = folder_path / "rust-output"
        rust_started = time.perf_counter()
        completed = subprocess.run(
            [str(executable), str(subset), str(rust_output)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        rust_process_sec = time.perf_counter() - rust_started
        actual_meta = json.loads((rust_output / "meta.json").read_text(encoding="utf-8"))
        shape = tuple(actual_meta["result"]["shape"])
        actual = read_array(rust_output / "image_0to1.f32", shape)
        actual_weight = read_array(rust_output / "weight_map.f32", shape)
        actual_selected = np.fromstring(
            (rust_output / "selected_indices.txt").read_text(encoding="utf-8"),
            sep="\n",
            dtype=np.int64,
        )
        rust_shifts = np.fromfile(rust_output / "alignment_shifts.f64", dtype="<f8").reshape(-1, 2)
        rust_quality = np.fromfile(rust_output / "alignment_quality.f64", dtype="<f8")
        reference_shape = tuple(actual_meta["result"]["alignment_reference_shape"])
        rust_reference = read_array(
            rust_output / "alignment_reference.f32",
            reference_shape,
        )
        shift_error = np.linalg.norm(
            rust_shifts - expected_alignment.shifts_xy,
            axis=1,
        )
        quality_correlation = float(
            np.corrcoef(rust_quality, expected_alignment.quality_score)[0, 1]
        )
        worst_shift = int(np.argmax(shift_error))
        image_diff = np.abs(actual.astype(np.float64) - expected.image_0to1.astype(np.float64))
        weight_nonzero = np.abs(expected.weight_map) > 1e-12
        weight_diff = np.abs(actual_weight.astype(np.float64) - expected.weight_map)
        relative = weight_diff[weight_nonzero] / np.abs(expected.weight_map[weight_nonzero])
        rust_timings = {
            "extract": float(actual_meta["extract_sec"]),
            "align": float(actual_meta["align_sec"]),
            **actual_meta.get("stage_sec", {}),
        }
        stage_speedups = {
            key: python_timings[key] / rust_timings[key]
            for key in python_timings
            if key != "total" and key in rust_timings and rust_timings[key] > 0.0
        }
        report = {
            "frames": len(FrameSequence(str(subset))),
            "python_derotation": expected_derot.__dict__,
            "rust_derotation": actual_meta["derotation"],
            "python_keep": expected_keep.__dict__,
            "rust_keep": actual_meta["keep"],
            "python_kernel": expected_kernel.__dict__,
            "rust_kernel": actual_meta["kernel"],
            "timings_sec": {
                "python": python_timings,
                "rust_process_wall": rust_process_sec,
                "rust": rust_timings,
                "rust_reported_total": actual_meta.get("total_sec"),
                "whole_pipeline_speedup": python_timings["total"] / rust_process_sec,
                "stage_speedups_python_over_rust": stage_speedups,
            },
            "selected_exact": bool(np.array_equal(actual_selected, expected_selected)),
            "selected_intersection": int(np.intersect1d(actual_selected, expected_selected).size),
            "python_selected_min_max": [int(expected_selected.min()), int(expected_selected.max())],
            "rust_selected_min_max": [int(actual_selected.min()), int(actual_selected.max())],
            "shift_max_abs": float(np.abs(rust_shifts - expected_alignment.shifts_xy).max()),
            "worst_shift_index": worst_shift,
            "worst_shift_norm": float(shift_error[worst_shift]),
            "worst_shift_rust": rust_shifts[worst_shift].tolist(),
            "worst_shift_python": expected_alignment.shifts_xy[worst_shift].tolist(),
            "quality_max_abs": float(
                np.abs(rust_quality - expected_alignment.quality_score).max()
            ),
            "quality_correlation": quality_correlation,
            "reference_max_abs": float(
                np.abs(
                    rust_reference.astype(np.float64)
                    - expected_alignment.reference_model.astype(np.float64)
                ).max()
            ),
            "reference_mean_abs": float(
                np.abs(
                    rust_reference.astype(np.float64)
                    - expected_alignment.reference_model.astype(np.float64)
                ).mean()
            ),
            "image_max_abs": float(image_diff.max(initial=0.0)),
            "image_mean_abs": float(image_diff.mean()),
            "weight_max_relative": float(relative.max(initial=0.0)),
            "python_fwhm": expected.est_fwhm_px,
            "rust_fwhm": actual_meta["result"]["fwhm"],
        }
        passed = (
            report["selected_exact"]
            and report["image_max_abs"] <= 1e-5
            and report["weight_max_relative"] <= 1e-5
            and abs(report["python_fwhm"] - report["rust_fwhm"]) <= 0.05
        )
        report["passed"] = passed
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
