"""Record the current Python lunar result at the source recording's native dimensions."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from peak import peak_rss

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.drizzle import run_drizzle
from core.extractor import extract_sequence
from core.io_formats import FrameSequence
from core.lunar_sampling import build_lunar_sampling_plan
from core.registration import align_and_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pattern", choices=["RGGB", "GBRG", "GRBG", "BGGR", "mono"])
    parser.add_argument("--keep", type=float, default=0.6)
    parser.add_argument("--scale", type=float, default=2)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--ap", type=int, default=0)
    parser.add_argument("--no-color-correction", action="store_true")
    parser.add_argument("--timing-only", action="store_true", help="Skip writing image, weights and alignment")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    seq = FrameSequence(str(args.source))
    pattern = args.pattern or seq.detected_bayer or "mono"
    bayer = pattern != "mono" and not seq.is_rgb
    pattern = pattern if bayer else "RGGB"
    try:
        ds = extract_sequence(seq, mode="lunar", is_color=bayer, bayer_pattern=pattern, crop_size=-2)
    finally:
        seq.close()
    extracted = perf_counter()
    try:
        ar = align_and_score(ds, bayer, pattern, ap_size=args.ap)
        aligned = perf_counter()
        eligible = np.flatnonzero(ds.included)
        settings = dict(use_rgb_align=not args.no_color_correction, keep_frac=args.keep)
        plan = build_lunar_sampling_plan(ds, ar, eligible, bayer, pattern, args.scale, **settings)
        size = (round(ds.crop_h * args.scale), round(ds.crop_w * args.scale))
        result = run_drizzle(ds, ar, eligible, bayer, pattern, args.scale, out_hw=size,
                             kernel="gaussian", param=args.sigma, use_flux_norm=True,
                             lunar_plan=plan, **settings)
        end = perf_counter()
        timings = dict(extract_s=extracted-start, align_s=aligned-extracted, reconstruct_s=end-aligned,
                       processing_s=end-start, frames=len(ds.crops), used=result.used_frames,
                       height=ds.crop_h, width=ds.crop_w, pattern=pattern if bayer else "mono/RGB",
                       reference=ar.lunar_ap.ref_frame_idx, aps=len(plan.aps), peak_rss_bytes=peak_rss(),
                       fwhm=result.est_fwhm_px, method=result.est_fwhm_method)
        print(json.dumps(timings), flush=True)
        (args.output / "timings.json").write_text(json.dumps(timings, indent=2))
        if args.timing_only:
            return
        np.save(args.output / "image.npy", result.image_0to1)
        np.save(args.output / "weights.npy", result.weight_map)
        selected = np.zeros_like(ar.lunar_ap.ap_valid)
        for i, ap in enumerate(plan.aps):
            selected[i, ap.indices] = True
        np.savez(args.output / "alignment.npz", global_xy=ar.shifts_xy, local_xy=ar.lunar_ap.ap_shifts,
                 centers=ar.lunar_ap.ap_centers, alpha=ar.alphas, scores=ar.lunar_ap.ap_quality,
                 valid=ar.lunar_ap.ap_valid, color_shift=list(ar.rgb_offsets_2x.values()),
                 color_scale=ar.rgb_scales, selected=selected)
    finally:
        ds.close()


if __name__ == "__main__":
    main()
