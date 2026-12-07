"""Benchmark the completed Wave 0 SER workload against Python core."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RUST_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RUST_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RUST_ROOT / "tools"))

from core.io_formats import FrameSequence


def rust_run(executable: Path, source: Path) -> tuple[float, float]:
    wall_start = time.perf_counter()
    completed = subprocess.run(
        [str(executable), str(source)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    wall_seconds = time.perf_counter() - wall_start
    match = re.search(r"PROCESSING_SECONDS=([0-9.]+)", completed.stderr)
    if match is None:
        raise RuntimeError("Rust benchmark did not report PROCESSING_SECONDS")
    return float(match.group(1)), wall_seconds


def python_io_workload(source: Path) -> tuple[int, int, int]:
    sequence = FrameSequence(str(source))
    indices = [
        0,
        len(sequence) // 4,
        len(sequence) // 2,
        len(sequence) * 3 // 4,
        len(sequence) - 1,
    ]
    checksum = 0
    minimum = 2**64 - 1
    maximum = 0
    for index in indices:
        frame, _ = sequence.read_frame(index)
        flat = np.asarray(frame).reshape(-1)
        checksum += int(flat.astype(np.uint64).sum(dtype=np.uint64))
        minimum = min(minimum, int(flat.min()))
        maximum = max(maximum, int(flat.max()))
        band = frame[800 : min(808, sequence.height)]
        checksum += int(band.astype(np.uint64).sum(dtype=np.uint64))
    timestamps = sequence.get_ser_timestamps()
    checksum += int(timestamps[0].view(np.uint64)) + int(
        timestamps[-1].view(np.uint64)
    )
    return checksum, minimum, maximum


def python_cold_process(source: Path) -> float:
    code = (
        "import sys;"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r});"
        f"sys.path.insert(0, {str(RUST_ROOT / 'tools')!r});"
        "from benchmark_wave0 import python_io_workload;"
        f"python_io_workload(__import__('pathlib').Path({str(source)!r}))"
    )
    started = time.perf_counter()
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ser", type=Path)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--skip-build", action="store_true")
    arguments = parser.parse_args()
    if arguments.runs < 1:
        parser.error("--runs must be at least 1")

    if not arguments.skip_build:
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "core-rs",
                "--example",
                "benchmark_ser",
            ],
            cwd=RUST_ROOT,
            check=True,
        )
    executable = RUST_ROOT / "target/release/examples/benchmark_ser.exe"

    python_io_workload(arguments.ser)
    rust_run(executable, arguments.ser)
    python_internal = []
    rust_internal = []
    rust_wall = []
    for _ in range(arguments.runs):
        started = time.perf_counter()
        python_io_workload(arguments.ser)
        python_internal.append(time.perf_counter() - started)
        internal, wall = rust_run(executable, arguments.ser)
        rust_internal.append(internal)
        rust_wall.append(wall)
    python_cold = [python_cold_process(arguments.ser) for _ in range(min(3, arguments.runs))]

    python_median = statistics.median(python_internal)
    rust_median = statistics.median(rust_internal)
    result = {
        "scope": "Wave 0 data path: five complete SER frames, row-band extraction, sums, extrema, and timestamps",
        "runs": arguments.runs,
        "seconds": {
            "python_internal_median": python_median,
            "rust_internal_median": rust_median,
            "rust_process_wall_median": statistics.median(rust_wall),
            "python_cold_process_median": statistics.median(python_cold),
        },
        "speedup": {
            "internal_python_over_rust": python_median / rust_median,
            "cold_process_python_over_rust": statistics.median(python_cold)
            / statistics.median(rust_wall),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
