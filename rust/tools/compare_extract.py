"""Compare Rust and Python extraction on a deterministic SER subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

RUST_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RUST_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.extractor import extract_sequence as python_extract
from core.io_formats import FrameSequence


def hash_bytes(parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def python_observation(dataset) -> dict[str, Any]:
    origins = np.asarray(dataset.origins, dtype="<i4").tobytes()
    centroids = np.asarray(dataset.centroids, dtype="<f8").tobytes()
    timestamps = np.asarray(dataset.timestamps_sec, dtype="<f8").tobytes()
    crops_hash = hash_bytes(
        np.asarray(dataset.crops[index], dtype="<f4").tobytes()
        for index in range(len(dataset.crops))
    )
    rgb_hash = None
    if dataset.rgb_crops is not None:
        rgb_hash = hash_bytes(
            np.asarray(dataset.rgb_crops[index, channel], dtype="<f4").tobytes()
            for index in range(len(dataset.rgb_crops))
            for channel in range(3)
        )
    return {
        "mode": dataset.mode,
        "is_color": dataset.is_color,
        "bayer": dataset.bayer_pattern.upper(),
        "frames": len(dataset.crops),
        "included": int(np.count_nonzero(dataset.included)),
        "included_indices": np.flatnonzero(dataset.included).tolist(),
        "origins": np.asarray(dataset.origins).tolist(),
        "centroids": np.asarray(dataset.centroids).tolist(),
        "timestamps": np.asarray(dataset.timestamps_sec).tolist(),
        "fluxes": np.asarray(dataset.fluxes).tolist(),
        "peaks": np.asarray(dataset.peaks).tolist(),
        "sharp_raw": np.asarray(dataset.sharp_raw).tolist(),
        "sharp_norm": np.asarray(dataset.sharp_norm).tolist(),
        "lap_norm": np.asarray(dataset.lap_norm).tolist(),
        "crop_h": dataset.crop_h,
        "crop_w": dataset.crop_w,
        "origins_sha256": hashlib.sha256(origins).hexdigest(),
        "centroids_sha256": hashlib.sha256(centroids).hexdigest(),
        "timestamps_sha256": hashlib.sha256(timestamps).hexdigest(),
        "crops_sha256": crops_hash,
        "rgb_crops_sha256": rgb_hash,
        "fluxes_median": float(np.median(dataset.fluxes)),
        "peaks_median": float(np.median(dataset.peaks)),
        "sharp_raw_median": float(np.median(dataset.sharp_raw)),
        "sharp_norm_median": float(np.median(dataset.sharp_norm)),
        "lap_norm_median": float(np.median(dataset.lap_norm)),
    }


def extract_subset(source: Path, target: Path, count: int, contiguous: bool) -> None:
    sequence = FrameSequence(str(source))
    count = min(count, len(sequence))
    indices = (
        np.arange(count, dtype=int)
        if contiguous
        else np.linspace(0, len(sequence) - 1, count, dtype=int)
    )
    ticks = sequence.get_ser_timestamps()
    base_tick = int(ticks[indices[0]] / 1e-7)
    frame_bytes = sequence.width * sequence.height * (1 if sequence.ser_info.pixel_depth <= 8 else 2)
    header = bytearray(178)
    header[:14] = b"LUCAM-RECORDER"
    struct.pack_into(
        "<7I",
        header,
        14,
        0,
        sequence.ser_info.color_id,
        0 if sequence.ser_info.little_endian else 1,
        sequence.width,
        sequence.height,
        sequence.ser_info.pixel_depth,
        len(indices),
    )
    with target.open("wb") as output:
        output.write(header)
        relative_ticks = []
        for index in indices:
            frame, _ = sequence.read_frame(int(index))
            if sequence.ser_info.pixel_depth <= 8:
                output.write(np.asarray(frame, dtype="u1").tobytes())
            else:
                dtype = "<u2" if sequence.ser_info.little_endian else ">u2"
                output.write(np.asarray(frame, dtype=dtype).tobytes())
            relative_ticks.append(int(round(ticks[index] / 1e-7)) - base_tick)
        output.write(np.asarray(relative_ticks, dtype="<i8").tobytes())
    assert target.stat().st_size >= 178 + len(indices) * frame_bytes


def compare(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    differences = []
    for key, expected_value in expected.items():
        actual_value = actual.get(key)
        if key in {
            "centroids_sha256",
            "fluxes_median",
            "peaks_median",
            "sharp_raw_median",
            "sharp_norm_median",
            "lap_norm_median",
        }:
            continue
        if key in {"origins", "included_indices"}:
            if actual_value != expected_value:
                mismatches = []
                for index, (expected_item, actual_item) in enumerate(
                    zip(expected_value, actual_value or [], strict=False)
                ):
                    if expected_item != actual_item:
                        mismatches.append((index, actual_item, expected_item))
                    if len(mismatches) >= 5:
                        break
                differences.append(
                    f"{key}: {len(expected_value)} values differ; first={mismatches}"
                )
            continue
        if key in {
            "centroids",
            "timestamps",
            "fluxes",
            "peaks",
            "sharp_raw",
            "sharp_norm",
            "lap_norm",
        }:
            expected_array = np.asarray(expected_value, dtype=np.float64)
            actual_array = np.asarray(actual_value, dtype=np.float64)
            if expected_array.shape != actual_array.shape:
                differences.append(
                    f"{key}: shape {actual_array.shape} != {expected_array.shape}"
                )
                continue
            absolute = np.abs(actual_array - expected_array)
            relative = absolute / np.maximum(np.abs(expected_array), 1e-12)
            max_absolute = float(absolute.max(initial=0.0))
            max_relative = float(relative.max(initial=0.0))
            tolerance = 1e-9 if key == "centroids" else 1e-12
            if (tolerance == 1e-9 and max_absolute > tolerance) or (
                tolerance == 1e-12 and max_relative > tolerance
            ):
                differences.append(
                    f"{key}: max_abs={max_absolute:.9g}, max_rel={max_relative:.9g}"
                )
            continue
        if isinstance(expected_value, float):
            if not np.isclose(actual_value, expected_value, rtol=0.0, atol=1e-12):
                differences.append(f"{key}: {actual_value!r} != {expected_value!r}")
        elif actual_value != expected_value:
            differences.append(f"{key}: {actual_value!r} != {expected_value!r}")
    return differences


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ser", type=Path)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--mode", choices=("planet", "lunar", "transit"), default="planet")
    parser.add_argument("--color", choices=("bayer", "mono"), default="bayer")
    parser.add_argument("--pattern", default="RGGB")
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--contiguous", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    arguments = parser.parse_args()
    if not arguments.skip_build:
        subprocess.run(
            ["cargo", "build", "--release", "-p", "core-rs", "--example", "inspect_extract"],
            cwd=RUST_ROOT,
            check=True,
        )
    executable = RUST_ROOT / "target/release/examples/inspect_extract.exe"
    with tempfile.TemporaryDirectory(prefix="astrodrizzle-extract-") as folder:
        subset = Path(folder) / "subset.ser"
        extract_subset(arguments.ser, subset, arguments.frames, arguments.contiguous)
        sequence = FrameSequence(str(subset))
        dataset = python_extract(
            sequence,
            arguments.mode,
            arguments.color == "bayer",
            arguments.pattern,
            arguments.crop,
        )
        try:
            expected = python_observation(dataset)
        finally:
            dataset.close()
            sequence.close()
        completed = subprocess.run(
            [
                str(executable),
                str(subset),
                arguments.mode,
                arguments.color,
                arguments.pattern,
                str(arguments.crop),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        actual = json.loads(completed.stdout)
        differences = compare(expected, actual)
        if differences:
            print("\n".join(differences))
            return 1
        print(json.dumps({
            "status": "match",
            "mode": arguments.mode,
            "frames": expected["frames"],
            "crop": [expected["crop_h"], expected["crop_w"]],
            "included": expected["included"],
            "crops_sha256": expected["crops_sha256"],
            "origins_sha256": expected["origins_sha256"],
            "centroids_sha256": expected["centroids_sha256"],
        }, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
