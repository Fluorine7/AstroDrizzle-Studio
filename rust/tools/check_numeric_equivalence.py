"""Apply ADR-004 to a Rust Drizzle result and the Python baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_ABS_TOLERANCE = 1e-5
WEIGHT_REL_TOLERANCE = 1e-5
WEIGHT_ZERO_SCALE = 1e-12
FWHM_TOLERANCE = 0.05


def scalar(archive: np.lib.npyio.NpzFile, key: str) -> Any:
    return archive[key].item()


def evaluate(expected_path: Path, actual_path: Path) -> dict[str, Any]:
    expected = np.load(expected_path, allow_pickle=False)
    actual = np.load(actual_path, allow_pickle=False)
    required = {
        "image_0to1",
        "weight_map",
        "selected_indices",
        "est_fwhm_px",
        "used_frames",
        "scale",
        "out_size",
        "kernel",
        "param",
        "is_color",
        "out_h",
        "out_w",
        "keep_pct",
    }
    missing_expected = sorted(required - set(expected.files))
    missing_actual = sorted(required - set(actual.files))
    if missing_expected or missing_actual:
        return {
            "passed": False,
            "missing_expected": missing_expected,
            "missing_actual": missing_actual,
        }

    expected_image = expected["image_0to1"]
    actual_image = actual["image_0to1"]
    expected_weight = expected["weight_map"]
    actual_weight = actual["weight_map"]
    failures: list[str] = []

    if expected_image.shape != actual_image.shape:
        failures.append(
            f"image shape {actual_image.shape} != {expected_image.shape}"
        )
        image_max_abs = float("inf")
        image_mean_abs = None
    else:
        image_difference = np.abs(actual_image.astype(np.float64) - expected_image)
        image_max_abs = float(image_difference.max(initial=0.0))
        image_mean_abs = float(image_difference.mean())
        if image_max_abs > IMAGE_ABS_TOLERANCE:
            failures.append(
                f"image max abs {image_max_abs:.9g} > {IMAGE_ABS_TOLERANCE:.9g}"
            )

    if expected_weight.shape != actual_weight.shape:
        failures.append(
            f"weight shape {actual_weight.shape} != {expected_weight.shape}"
        )
        weight_max_relative = float("inf")
        weight_max_abs_zero = float("inf")
    else:
        weight_difference = np.abs(
            actual_weight.astype(np.float64) - expected_weight
        )
        nonzero = np.abs(expected_weight) > WEIGHT_ZERO_SCALE
        zero = ~nonzero
        weight_max_relative = float(
            (
                weight_difference[nonzero]
                / np.abs(expected_weight[nonzero])
            ).max(initial=0.0)
        )
        weight_max_abs_zero = float(
            weight_difference[zero].max(initial=0.0)
        )
        if weight_max_relative > WEIGHT_REL_TOLERANCE:
            failures.append(
                "weight max relative "
                f"{weight_max_relative:.9g} > {WEIGHT_REL_TOLERANCE:.9g}"
            )
        if weight_max_abs_zero > IMAGE_ABS_TOLERANCE:
            failures.append(
                "weight max absolute near zero "
                f"{weight_max_abs_zero:.9g} > {IMAGE_ABS_TOLERANCE:.9g}"
            )

    expected_indices = np.asarray(expected["selected_indices"])
    actual_indices = np.asarray(actual["selected_indices"])
    selected_indices_equal = bool(
        expected_indices.shape == actual_indices.shape
        and np.array_equal(expected_indices, actual_indices)
    )
    if not selected_indices_equal:
        failures.append("selected frame indices differ")

    discrete_keys = [
        "used_frames",
        "out_size",
        "kernel",
        "is_color",
        "out_h",
        "out_w",
        "keep_pct",
    ]
    for key in discrete_keys:
        if scalar(expected, key) != scalar(actual, key):
            failures.append(
                f"{key}: {scalar(actual, key)!r} != {scalar(expected, key)!r}"
            )

    for key, tolerance in (("scale", 1e-12), ("param", 1e-12)):
        difference = abs(float(scalar(actual, key)) - float(scalar(expected, key)))
        if difference > tolerance:
            failures.append(f"{key}: difference {difference:.9g} > {tolerance:.9g}")

    fwhm_difference = abs(
        float(scalar(actual, "est_fwhm_px"))
        - float(scalar(expected, "est_fwhm_px"))
    )
    if fwhm_difference > FWHM_TOLERANCE:
        failures.append(
            f"FWHM difference {fwhm_difference:.9g} > {FWHM_TOLERANCE:.9g}"
        )

    return {
        "passed": not failures,
        "tolerances": {
            "image_max_abs": IMAGE_ABS_TOLERANCE,
            "weight_max_relative": WEIGHT_REL_TOLERANCE,
            "fwhm_abs": FWHM_TOLERANCE,
        },
        "measured": {
            "image_max_abs": image_max_abs,
            "image_mean_abs": image_mean_abs,
            "weight_max_relative": weight_max_relative,
            "weight_max_abs_near_zero": weight_max_abs_zero,
            "selected_indices_exact": selected_indices_equal,
            "selected_frames": int(actual_indices.size),
            "fwhm_abs": fwhm_difference,
        },
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    arguments = parser.parse_args()
    result = evaluate(arguments.expected, arguments.actual)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
