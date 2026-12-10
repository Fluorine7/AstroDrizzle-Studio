"""Compare Python HWC and native planar linear products in bounded memory."""
import argparse
import json
from pathlib import Path

import numpy as np


def max_delta(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0))


def compare(reference, native):
    old = json.loads((reference / "timings.json").read_text())
    new = json.loads((native / "timings.json").read_text())
    for key in ("used", "frames", "reference", "aps", "width", "height"):
        if old[key] != new[key]:
            raise ValueError(f"{key}: Python {old[key]}, C++ {new[key]}")
    ar = json.loads((native / "alignment.json").read_text())
    aps = ar["aps"]
    result = {}
    with np.load(reference / "alignment.npz") as ref:
        for key, data in (("global_xy", ar["global_xy"]), ("local_xy", [ap["local_xy"] for ap in aps]),
                          ("centers", [ap["center"] for ap in aps]), ("alpha", ar["alpha"]),
                          ("scores", [ap["quality"] for ap in aps]), ("color_scale", ar["color_scale"]),
                          ("color_shift", np.array(ar["color_shift"])*2)):
            result[key] = max_delta(ref[key], data)
        result["valid_mismatches"] = int(np.count_nonzero(ref["valid"] != [ap["valid"] for ap in aps]))
        selected = np.zeros_like(ref["selected"], dtype=bool)
        for i, ap in enumerate(aps):
            selected[i, ap["selected"]] = True
        result["selection_mismatches"] = int(np.sum(np.any(selected != ref["selected"], axis=1)))
    h, w, c = new["output_height"], new["output_width"], new["channels"]
    for name in ("image", "weights"):
        py = np.load(reference / (name+".npy"), mmap_mode="r")
        py = np.moveaxis(py, 2, 0) if py.ndim == 3 else py[None]
        if py.shape != (c,h,w):
            raise ValueError(f"Output dimensions differ: {name}")
        cc = np.memmap(native / (name+".f32"), "<f4", mode="r", shape=(c,h,w))
        maximum = squared = peak = 0.
        mask_errors = 0
        for i in range(c):
            for y in range(0,h,64):
                a, b = py[i,y:y+64], cc[i,y:y+64]
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"Non-finite values in {name}")
                d = np.subtract(a, b, dtype=np.float64)
                maximum = max(maximum, float(np.abs(d).max()))
                squared += np.sum(d*d)
                peak = max(peak, float(np.abs(a).max()))
                if name == "weights":
                    mask_errors += int(np.count_nonzero((a > 1e-12) != (b > 1e-12)))
        result[name + "_max"] = maximum
        result[name + "_rms"] = float(np.sqrt(squared / cc.size))
        if name == "weights":
            result["coverage_mismatches"] = mask_errors
            result["weights_max_over_peak"] = maximum / max(peak, 1e-12)
    if "fwhm" in old:
        result["fwhm_delta_px"] = abs(new["fwhm"] - old["fwhm"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    metrics = compare(args.reference, args.native)
    print(json.dumps(metrics, indent=2), flush=True)
    # Coverage and AP membership are discrete. Float products are evaluated on their native scale.
    limits = {"coverage_mismatches": 0, "selection_mismatches": 0, "valid_mismatches": 0,
              "centers": 0, "global_xy": 0.001, "local_xy": 0.005, "color_shift": 0.001,
              "color_scale": 0.000001, "alpha": 0.00001, "image_max": 1/65535,
              "weights_max_over_peak": 0.0001, "fwhm_delta_px": 0.01}
    failed = [key for key, limit in limits.items() if key in metrics and metrics[key] > limit]
    if failed:
        raise SystemExit("Parity gate failed: " + ", ".join(failed))
