"""Fast frame extraction, target tracking, static-object masking, and Bayer-safe sharpness scoring."""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .io_formats import FrameSequence, bayer_channel_slices

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class ExtractedDataset:
    source_path: str
    mode: str                    # "planet" or "transit"
    is_color: bool
    bayer_pattern: str
    crop_size: int
    raw_max: float
    frame_names: list[str]
    crops: np.ndarray            # (N, C, C) raw pixel dtype (uint8 / uint16 / float32), TOP-DOWN, even origin
    origins: np.ndarray          # (N, 2) even global (x0, y0)
    centroids: np.ndarray        # (N, 2) global initial (cx, cy)
    timestamps_sec: np.ndarray   # (N,) relative seconds from frame 0
    fluxes: np.ndarray           # (N,)
    peaks: np.ndarray            # (N,)
    sharp_raw: np.ndarray        # (N,)
    sharp_norm: np.ndarray       # (N,)
    lap_norm: np.ndarray         # (N,)
    included: np.ndarray         # (N,) bool
    exclude_reasons: list[str]   # (N,) "" if included else reason
    bg_vals: np.ndarray          # (N, 4) for Bayer (R, G1, G2, B) or (N, 1) for Mono
    static_masks: Optional[np.ndarray]  # (N, C, C) bool (True=valid, False=masked static object) or None
    static_centers: list[Tuple[float, float]]
    sensor_width: int
    sensor_height: int


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy square/separable morphological dilation of a 2D bool mask."""
    if radius <= 0 or not np.any(mask):
        return mask
    h, w = mask.shape
    p = np.pad(mask, radius, mode="constant", constant_values=False)
    out_y = np.zeros((h, w + 2 * radius), dtype=bool)
    for dy in range(2 * radius + 1):
        out_y |= p[dy : dy + h, :]
    out = np.zeros((h, w), dtype=bool)
    for dx in range(2 * radius + 1):
        out |= out_y[:, dx : dx + w]
    return out


def _compute_sharpness_and_bg(
    crop: np.ndarray,
    lcy: int,
    lcx: int,
    is_color: bool,
    bayer_pattern: str,
    static_mask: Optional[np.ndarray],
    raw_max: float,
) -> Tuple[float, float, float, np.ndarray]:
    """
    Compute Bayer-safe (or Mono) sharpness metrics and outer-border sky medians.
    For color: uses diagonal adjacent Green pixels (exact distance sqrt(2) px, zero Bayer bias).
    """
    cs = crop.shape[0]
    f_crop = crop.astype(np.float64)

    # Outer 12-px border sky background per channel
    border = np.zeros((cs, cs), dtype=bool)
    m_b = min(12, cs // 6)
    border[:m_b, :] = True
    border[-m_b:, :] = True
    border[:, :m_b] = True
    border[:, -m_b:] = True
    if static_mask is not None:
        b_valid = border & static_mask
        if np.sum(b_valid) < 40:
            b_valid = border
    else:
        b_valid = border

    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        bg = np.zeros(4, dtype=np.float64)
        for idx_c, key in enumerate(("R", "G1", "G2", "B")):
            dy, dx = slices[key]
            sub_b = f_crop[dy::2, dx::2]
            sub_m = b_valid[dy::2, dx::2]
            vals = sub_b[sub_m]
            bg[idx_c] = float(np.median(vals)) if vals.size > 0 else float(np.median(sub_b))
        mean_bg = float(np.mean(bg))
    else:
        vals = f_crop[b_valid]
        bg0 = float(np.median(vals)) if vals.size > 0 else float(np.median(f_crop))
        bg = np.array([bg0], dtype=np.float64)
        mean_bg = bg0

    # Central 56x56 (or smaller if crop_size < 64) even-aligned sharpness box around local peak
    half_box = min(28, (cs // 2) - 4)
    half_box = max(8, (half_box // 2) * 2)
    by0 = max(0, min(cs - 2 * half_box, ((lcy - half_box) // 2) * 2))
    bx0 = max(0, min(cs - 2 * half_box, ((lcx - half_box) // 2) * 2))
    by1 = by0 + 2 * half_box
    bx1 = bx0 + 2 * half_box
    s = np.maximum(f_crop[by0:by1, bx0:bx1] - mean_bg, 0.0)

    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        g1 = s[slices["G1"][0] :: 2, slices["G1"][1] :: 2]
        g2 = s[slices["G2"][0] :: 2, slices["G2"][1] :: 2]
        # Adjacent diagonal G1-G2 differences (invariant to checkerboard pattern)
        if slices["G1"] == (0, 1):
            # G1 at (2r, 2c+1), G2 at (2r+1, 2c)
            dg_a = g1 - g2
            dg_b = g1[:, :-1] - g2[:, 1:]
            dg_c = g1[1:, :] - g2[:-1, :]
            dg_d = g1[1:, :-1] - g2[:-1, 1:]
            lap_g = 4.0 * g2[:-1, 1:] - (g1[:-1, 1:] + g1[:-1, :-1] + g1[1:, 1:] + g1[1:, :-1])
        else:
            # RGGB/BGGR: G1 at (0,0)? No, in RGGB: G1=(0,1), G2=(1,0). In GRBG/GBRG: G1=(0,0), G2=(1,1)!
            # G1 at (2r, 2c), G2 at (2r+1, 2c+1)
            dg_a = g1 - g2
            dg_b = g1[:, 1:] - g2[:, :-1]
            dg_c = g1[1:, :] - g2[:-1, :]
            dg_d = g1[1:, 1:] - g2[:-1, :-1]
            lap_g = 4.0 * g2[:-1, :-1] - (g1[:-1, :-1] + g1[:-1, 1:] + g1[1:, :-1] + g1[1:, 1:])
        grad_e = float(np.sum(dg_a * dg_a) + np.sum(dg_b * dg_b) + np.sum(dg_c * dg_c) + np.sum(dg_d * dg_d))
        lap_e = float(np.sum(lap_g * lap_g))
        g_sum = float(np.sum(g1) + np.sum(g2))
        norm_denom = max(g_sum, 1e-6 * raw_max)
    else:
        gx = s[:, 2:] - s[:, :-2]
        gy = s[2:, :] - s[:-2, :]
        grad_e = float(np.sum(gx[1:-1, :] ** 2 + gy[:, 1:-1] ** 2))
        lap = 4.0 * s[1:-1, 1:-1] - (s[:-2, 1:-1] + s[2:, 1:-1] + s[1:-1, :-2] + s[1:-1, 2:])
        lap_e = float(np.sum(lap * lap))
        norm_denom = max(float(np.sum(s)), 1e-6 * raw_max)

    sharp_raw = float(np.sqrt(grad_e))
    sharp_norm = float(np.sqrt(grad_e) / norm_denom * 1e3)
    lap_norm = float(np.sqrt(lap_e) / norm_denom * 1e3)
    return sharp_raw, sharp_norm, lap_norm, bg


def extract_sequence(
    seq: FrameSequence,
    mode: str,
    is_color: bool,
    bayer_pattern: str,
    crop_size: int = 128,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> ExtractedDataset:
    """
    Extract centered even-origin crops from all frames in `seq`.
    mode: "planet" (stationary/slow-drift target) or "transit" (fast-moving target like ISS).
    """
    n_frames = len(seq)
    h, w = seq.height, seq.width
    max_even = min((h // 2) * 2, (w // 2) * 2)
    if int(crop_size) <= 0:
        crop_size = max_even
    else:
        crop_size = (int(crop_size) // 2) * 2
        crop_size = max(32, min(crop_size, max_even))
    half_crop = crop_size // 2
    raw_max = seq.raw_max

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    report(2, f"准备提取 {n_frames} 帧 ({w}×{h})...")

    # Pre-scan for transit mode (temporal median) or planet mode (Y-band optimization)
    med_bg: Optional[np.ndarray] = None
    static_dilated: Optional[np.ndarray] = None
    static_centers: list[Tuple[float, float]] = []
    y_band: Optional[Tuple[int, int]] = None

    if mode == "transit":
        n_sample = min(n_frames, 31)
        s_idx = np.linspace(0, n_frames - 1, n_sample, dtype=int)
        report(5, f"凌过模式：采样 {n_sample} 帧计算静态背景中值...")
        sample_stack = np.empty((n_sample, h, w), dtype=np.float64)
        for j, idx in enumerate(s_idx):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            arr, _ = seq.read_frame(int(idx))
            sample_stack[j] = arr
        med_bg = np.median(sample_stack, axis=0)
        sky_med = float(np.median(med_bg))
        sky_mad = float(np.median(np.abs(med_bg - sky_med)))
        thresh_static = max(10.0 * sky_mad, 0.004 * raw_max)
        raw_static = (med_bg - sky_med) > thresh_static
        if np.any(raw_static):
            # Find connected-ish bbox center for reporting
            sy, sx = np.where(raw_static)
            static_centers.append((float(np.mean(sx)), float(np.mean(sy))))
            static_dilated = _dilate_mask(raw_static, radius=14)
            report(12, f"检测到静态天体（例如背景行星）于 ({static_centers[0][0]:.1f}, {static_centers[0][1]:.1f})，已建立自动掩膜")
        else:
            static_dilated = None
    else:
        # Planet mode: sample 15 frames to bound Y-band when sensor is tall
        if h > crop_size * 2 + 120:
            s_idx = np.linspace(0, n_frames - 1, min(n_frames, 15), dtype=int)
            ys_s = []
            for idx in s_idx:
                if cancel_flag and cancel_flag():
                    raise InterruptedError("已取消")
                arr, _ = seq.read_frame(int(idx))
                arr_f = arr.astype(np.float64)
                b2 = arr_f[0::2, 0::2] + arr_f[0::2, 1::2] + arr_f[1::2, 0::2] + arr_f[1::2, 1::2]
                by, _ = np.unravel_index(np.argmax(b2), b2.shape)
                ys_s.append(by * 2)
            margin = crop_size + 48
            yb0 = max(0, ((min(ys_s) - margin) // 2) * 2)
            yb1 = min(h, ((max(ys_s) + margin) // 2) * 2)
            if yb1 - yb0 < h - 40:
                y_band = (yb0, yb1)

    # Probe frame 0 dtype
    arr0, _ = seq.read_frame(0)
    crop_dtype = arr0.dtype

    crops = np.empty((n_frames, crop_size, crop_size), dtype=crop_dtype)
    origins = np.empty((n_frames, 2), dtype=np.int32)
    centroids = np.empty((n_frames, 2), dtype=np.float64)
    timestamps = np.full(n_frames, np.nan, dtype=np.float64)
    fluxes = np.empty(n_frames, dtype=np.float64)
    peaks = np.empty(n_frames, dtype=np.float64)
    sharp_raw = np.empty(n_frames, dtype=np.float64)
    sharp_norm = np.empty(n_frames, dtype=np.float64)
    lap_norm = np.empty(n_frames, dtype=np.float64)
    included = np.ones(n_frames, dtype=bool)
    exclude_reasons = [""] * n_frames
    bg_vals = np.empty((n_frames, 4 if is_color else 1), dtype=np.float64)
    static_masks = np.ones((n_frames, crop_size, crop_size), dtype=bool) if static_dilated is not None else None

    def process_one(k: int) -> None:
        if cancel_flag and cancel_flag():
            return
        if y_band is not None:
            band, ts = seq.read_frame(k, y_band_td=y_band)
            y_off = y_band[0]
            bh = band.shape[0]
        else:
            band, ts = seq.read_frame(k, y_band_td=None)
            y_off = 0
            bh = h

        if ts is not None:
            timestamps[k] = ts

        arr_f = band.astype(np.float64)
        if mode == "transit" and med_bg is not None:
            det = arr_f - med_bg
        else:
            det = arr_f

        # 2x2 binned peak detection (Bayer-invariant!)
        eh = (bh // 2) * 2
        ew = (w // 2) * 2
        b2 = (
            det[0:eh:2, 0:ew:2]
            + det[0:eh:2, 1:ew:2]
            + det[1:eh:2, 0:ew:2]
            + det[1:eh:2, 1:ew:2]
        )
        by, bx = np.unravel_index(np.argmax(b2), b2.shape)
        ly, lx = by * 2, bx * 2
        gy_p = y_off + ly
        gx_p = lx

        # Fallback to full frame if planet drifted near y_band border
        if y_band is not None and (ly < half_crop + 12 or ly > bh - half_crop - 12):
            band, ts = seq.read_frame(k, y_band_td=None)
            y_off = 0
            bh = h
            arr_f = band.astype(np.float64)
            det = arr_f
            b2 = (
                det[0 : (h // 2) * 2 : 2, 0 : ew : 2]
                + det[0 : (h // 2) * 2 : 2, 1 : ew : 2]
                + det[1 : (h // 2) * 2 : 2, 0 : ew : 2]
                + det[1 : (h // 2) * 2 : 2, 1 : ew : 2]
            )
            by, bx = np.unravel_index(np.argmax(b2), b2.shape)
            gy_p, gx_p = by * 2, bx * 2

        x0 = ((gx_p - half_crop) // 2) * 2
        y0 = ((gy_p - half_crop) // 2) * 2
        x0 = max(0, min(((w - crop_size) // 2) * 2, x0))
        y0 = max(0, min(((h - crop_size) // 2) * 2, y0))
        x0 = (x0 // 2) * 2
        y0 = (y0 // 2) * 2

        crop = band[y0 - y_off : y0 - y_off + crop_size, x0 : x0 + crop_size]
        crops[k] = crop
        origins[k, 0] = x0
        origins[k, 1] = y0

        det_crop = det[y0 - y_off : y0 - y_off + crop_size, x0 : x0 + crop_size]
        sm_crop = None
        if static_masks is not None and static_dilated is not None:
            sm_crop = ~static_dilated[y0 : y0 + crop_size, x0 : x0 + crop_size]
            static_masks[k] = sm_crop

        lcx = gx_p - x0
        lcy = gy_p - y0

        sr, sn, ln, bg = _compute_sharpness_and_bg(
            crop, lcy, lcx, is_color, bayer_pattern, sm_crop, raw_max
        )
        sharp_raw[k] = sr
        sharp_norm[k] = sn
        lap_norm[k] = ln
        bg_vals[k] = bg

        mean_bg = float(np.mean(bg))
        if mode == "transit":
            sig_patch = det_crop
        else:
            sig_patch = crop.astype(np.float64) - mean_bg

        # Centroid and flux in 64x64 box around peak
        cy0, cy1 = max(0, lcy - 32), min(crop_size, lcy + 32)
        cx0, cx1 = max(0, lcx - 32), min(crop_size, lcx + 32)
        p_box = sig_patch[cy0:cy1, cx0:cx1]
        noise_floor = max(0.008 * raw_max, 3.0) if raw_max <= 300 else max(0.0015 * raw_max, 25.0)
        w_box = np.maximum(p_box - noise_floor, 0.0)
        fl = float(w_box.sum())
        pk = float(p_box.max())
        fluxes[k] = fl
        peaks[k] = pk
        if fl > 0.0:
            yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
            centroids[k, 0] = x0 + float((w_box * xx).sum() / fl)
            centroids[k, 1] = y0 + float((w_box * yy).sum() / fl)
        else:
            centroids[k, 0] = float(gx_p)
            centroids[k, 1] = float(gy_p)

        # Edge-clipping detection in transit mode
        if mode == "transit":
            edge_thresh = max(0.05 * pk, 0.01 * raw_max)
            clipped = False
            if y0 == 0 and np.max(det_crop[:2, :]) > edge_thresh:
                clipped = True
            elif y0 + crop_size >= h - 1 and np.max(det_crop[-2:, :]) > edge_thresh:
                clipped = True
            elif x0 == 0 and np.max(det_crop[:, :2]) > edge_thresh:
                clipped = True
            elif x0 + crop_size >= w - 1 and np.max(det_crop[:, -2:]) > edge_thresh:
                clipped = True
            if clipped:
                included[k] = False
                exclude_reasons[k] = "画面边缘截断"

    # Parallel extraction using ThreadPool (NumPy releases GIL + fast parallel disk read)
    n_workers = min(8, os.cpu_count() or 4)
    batch = max(1, min(100, n_frames // 20 or 1))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        done = 0
        for s0 in range(0, n_frames, batch):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            s1 = min(n_frames, s0 + batch)
            list(ex.map(process_one, range(s0, s1)))
            done = s1
            pct = 15 + int(75 * done / n_frames)
            report(pct, f"已提取 {done} / {n_frames} 帧...")

    if cancel_flag and cancel_flag():
        raise InterruptedError("已取消")

    # Transit mode: auto-exclude empty/no-target frames based on flux median
    if mode == "transit" and n_frames >= 3:
        pos_fl = fluxes[included]
        if pos_fl.size > 0:
            med_fl = float(np.median(pos_fl))
            for k in range(n_frames):
                if included[k] and fluxes[k] < 0.20 * med_fl:
                    included[k] = False
                    exclude_reasons[k] = "无目标/过暗"

    # Normalize timestamps cleanly
    if seq.kind == "ser" and seq.ser_info is not None:
        timestamps = seq.get_ser_timestamps()
    elif np.any(np.isnan(timestamps)):
        timestamps = np.arange(n_frames, dtype=np.float64) / 30.0
    else:
        # Handle midnight wraparound
        t0 = timestamps[0]
        for k in range(1, n_frames):
            if timestamps[k] < timestamps[k - 1] - 43200.0:
                timestamps[k:] += 86400.0
                break
        timestamps = timestamps - t0

    n_inc = int(included.sum())
    report(95, f"提取完成：共 {n_frames} 帧，有效 {n_inc} 帧")
    return ExtractedDataset(
        source_path=seq.source_path,
        mode=mode,
        is_color=is_color,
        bayer_pattern=bayer_pattern,
        crop_size=crop_size,
        raw_max=raw_max,
        frame_names=list(seq.frame_names),
        crops=crops,
        origins=origins,
        centroids=centroids,
        timestamps_sec=timestamps,
        fluxes=fluxes,
        peaks=peaks,
        sharp_raw=sharp_raw,
        sharp_norm=sharp_norm,
        lap_norm=lap_norm,
        included=included,
        exclude_reasons=exclude_reasons,
        bg_vals=bg_vals,
        static_masks=static_masks,
        static_centers=static_centers,
        sensor_width=w,
        sensor_height=h,
    )
