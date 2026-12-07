"""Compare Wave 0 SER observations from Python core and Rust core-rs.

The comparison reads only five full frames indirectly through fixed row bands.
It leaves no intermediate files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

RUST_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RUST_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.io_formats import FrameSequence, read_fits_frame_topdown, write_fits_float32


def python_observation(path: Path) -> dict[str, Any]:
    sequence = FrameSequence(str(path))
    indices = sorted({0, len(sequence) // 4, len(sequence) // 2, len(sequence) * 3 // 4, len(sequence) - 1})
    rows = (800, min(808, sequence.height))
    samples = []
    for index in indices:
        full, timestamp = sequence.read_frame(index)
        frame = full[slice(*rows)]
        flat = np.asarray(frame).reshape(-1)
        full_flat = np.asarray(full).reshape(-1)
        hash_dtype = "<u2" if full.dtype == np.uint16 else "u1"
        full_sha256 = hashlib.sha256(full.astype(hash_dtype, copy=False).tobytes()).hexdigest()
        center = []
        height, width = frame.shape[:2]
        for dy in range(4):
            for dx in range(4):
                center.append(int(frame[height // 2 + dy, width // 2 + dx]))
        samples.append({
            "index": index,
            "row_band": list(rows),
            "full_image": {
                "width": sequence.width,
                "height": sequence.height,
                "sum": int(full_flat.astype(np.uint64).sum(dtype=np.uint64)),
                "min": int(full_flat.min()),
                "max": int(full_flat.max()),
                "sha256": full_sha256,
            },
            "row_band_summary": {
                "sum": int(flat.astype(np.uint64).sum(dtype=np.uint64)),
                "min": int(flat.min()),
                "max": int(flat.max()),
                "sha256": hashlib.sha256(flat.astype(hash_dtype, copy=False).tobytes()).hexdigest(),
            },
            "first_values": [int(value) for value in flat[:16]],
            "center_values": center,
            "timestamp_sec": timestamp,
        })
    timestamps = sequence.get_ser_timestamps()
    return {
        "path": str(sequence.source_path),
        "version": sequence.ser_info.version if hasattr(sequence.ser_info, "version") else 0,
        "width": sequence.width,
        "height": sequence.height,
        "pixel_depth": sequence.ser_info.pixel_depth,
        "color_id": sequence.ser_info.color_id,
        "bayer": sequence.detected_bayer,
        "little_endian": sequence.ser_info.little_endian,
        "frame_count": len(sequence),
        "has_timestamps": sequence.ser_info.has_timestamps,
        "raw_max": sequence.raw_max,
        "samples": samples,
        "timestamp_samples": [
            {"index": index, "value": float(timestamps[index])} for index in indices
        ],
    }


def compare(left: Any, right: Any, path: str = "$") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        differences = []
        for key in sorted(set(left) | set(right)):
            if key not in left:
                differences.append(f"{path}.{key}: missing in Python")
            elif key not in right:
                differences.append(f"{path}.{key}: missing in Rust")
            else:
                differences.extend(compare(left[key], right[key], f"{path}.{key}"))
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [f"{path}: length {len(left)} != {len(right)}"]
        differences = []
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            differences.extend(compare(a, b, f"{path}[{index}]"))
        return differences
    if isinstance(left, float) or isinstance(right, float):
        if not np.isclose(float(left), float(right), rtol=0.0, atol=1e-12):
            return [f"{path}: {left!r} != {right!r}"]
        return []
    if left != right:
        return [f"{path}: {left!r} != {right!r}"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ser", type=Path)
    parser.add_argument(
        "--rust-example",
        type=Path,
        default=RUST_ROOT / "target/debug/examples/inspect_ser.exe",
    )
    arguments = parser.parse_args()

    subprocess.run(
        ["cargo", "build", "-p", "core-rs", "--example", "inspect_ser"],
        check=True,
        cwd=RUST_ROOT,
    )
    subprocess.run(
        ["cargo", "build", "-p", "core-rs", "--example", "inspect_fits"],
        check=True,
        cwd=RUST_ROOT,
    )
    rust_ser_example = RUST_ROOT / "target/debug/examples/inspect_ser.exe"
    rust_fits_example = RUST_ROOT / "target/debug/examples/inspect_fits.exe"
    completed = subprocess.run(
        [str(rust_ser_example), str(arguments.ser)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    rust = json.loads(completed.stdout)
    python = python_observation(arguments.ser)
    differences = compare(python, rust)
    fits_result = compare_fits(rust_fits_example)
    if differences:
        print("\n".join(differences))
        return 1
    if not fits_result["matches"]:
        print("\n".join(fits_result["differences"]))
        return 1
    print(json.dumps({
        "status": "match",
        "frame_count": python["frame_count"],
        "sampled_frames": [sample["index"] for sample in python["samples"]],
        "timestamp_samples": python["timestamp_samples"],
        "fits_roundtrip": {
            "python_to_rust": "match",
            "rust_to_python": "match",
        },
    }, ensure_ascii=False, indent=2))
    return 0


def compare_fits(rust_fits_example: Path) -> dict[str, Any]:
    differences: list[str] = []
    with tempfile.TemporaryDirectory(prefix="astrodrizzle-wave0-") as folder:
        folder_path = Path(folder)
        python_path = folder_path / "python.fits"
        expected = np.array(
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            dtype=np.float32,
        )
        write_fits_float32(str(python_path), expected, False)
        completed = subprocess.run(
            [str(rust_fits_example), "inspect", str(python_path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        rust_read = json.loads(completed.stdout)
        actual = np.asarray(rust_read["pixels"], dtype=np.float32).reshape(rust_read["height"], rust_read["width"])
        if not np.allclose(actual, expected, rtol=0.0, atol=1e-6):
            differences.append("Python FITS -> Rust pixels mismatch")
        if rust_read["header"].get("ROWORDER") != "BOTTOM-UP":
            differences.append("Python FITS ROWORDER was not observed by Rust")

        rust_path = folder_path / "rust.fits"
        subprocess.run(
            [str(rust_fits_example), "write-sample", str(rust_path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        _, roundtrip = read_fits_frame_topdown(str(rust_path))
        rust_expected = np.array(
            [[0.125, 0.25, 0.375], [0.5, 0.625, 0.75]],
            dtype=np.float32,
        )
        if not np.allclose(roundtrip, rust_expected, rtol=0.0, atol=1e-6):
            differences.append("Rust FITS -> Python pixels mismatch")
    return {"matches": not differences, "differences": differences}


if __name__ == "__main__":
    raise SystemExit(main())
