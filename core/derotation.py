"""Alt-Az field rotation calculator and image-based auto-derotation estimator."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .drizzle import run_drizzle
from .extractor import ExtractedDataset
from .registration import AlignmentResult

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class DerotationEstimate:
    rate_deg_per_min: float
    total_deg: float
    duration_sec: float
    correlation: float
    method: str


def calc_altaz_rate_deg_per_min(lat_deg: float, alt_deg: float, az_deg: float) -> float:
    """
    Theoretical Alt-Azimuth field rotation rate (deg/min):
      omega = 0.25068 * cos(lat) * cos(az) / cos(alt)
    where az is azimuth from North (N=0, E=90, S=180, W=270), alt is altitude above horizon.
    """
    cos_alt = math.cos(math.radians(alt_deg))
    if abs(cos_alt) < 1e-3:
        cos_alt = 1e-3 if cos_alt >= 0 else -1e-3
    rate = 0.25068 * math.cos(math.radians(lat_deg)) * math.cos(math.radians(az_deg)) / cos_alt
    return float(rate)


def _sample_bilinear(img: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    h, w = img.shape
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    wy = y - y0
    wx = x - x0
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    return (
        (1.0 - wy) * (1.0 - wx) * img[y0c, x0c]
        + (1.0 - wy) * wx * img[y0c, x1c]
        + wy * (1.0 - wx) * img[y1c, x0c]
        + wy * wx * img[y1c, x1c]
    )


def estimate_field_rotation(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    is_color: bool,
    bayer_pattern: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> DerotationEstimate:
    """
    Measure actual Alt-Az field rotation directly from early vs late sub-stacks.
    Returns DerotationEstimate with rate_deg_per_min matching core/drizzle.py sign convention.
    """
    inc_idx = np.where(dataset.included)[0]
    if inc_idx.size < 16:
        return DerotationEstimate(0.0, 0.0, 0.0, 1.0, "帧数不足，跳过场旋测算")

    ts = dataset.timestamps_sec[inc_idx]
    duration = float(ts.max() - ts.min())
    if duration < 2.0:
        return DerotationEstimate(0.0, 0.0, duration, 1.0, "拍摄时长 < 2s，无需消场旋")

    if progress_cb:
        progress_cb(15, "分段重建首/尾子堆栈以测算实际场旋...")

    order_t = inc_idx[np.argsort(ts)]
    q_n = max(8, len(order_t) // 4)
    early_idx = order_t[:q_n]
    late_idx = order_t[-q_n:]

    out_sz = 256
    res_e = run_drizzle(
        dataset, align_res, early_idx, is_color, bayer_pattern,
        scale=2.0, out_size=out_sz, kernel="gaussian", param=0.45,
        use_flux_norm=True, use_quality_weights=False, use_rgb_align=is_color,
    )
    res_l = run_drizzle(
        dataset, align_res, late_idx, is_color, bayer_pattern,
        scale=2.0, out_size=out_sz, kernel="gaussian", param=0.45,
        use_flux_norm=True, use_quality_weights=False, use_rgb_align=is_color,
    )

    if progress_cb:
        progress_cb(65, "拟合首尾帧旋转角度...")

    le = res_e.image_0to1.mean(axis=-1) if res_e.image_0to1.ndim == 3 else res_e.image_0to1
    ll = res_l.image_0to1.mean(axis=-1) if res_l.image_0to1.ndim == 3 else res_l.image_0to1

    # Mask out central core (rotation insensitive) and emphasize rings/outer features + faint moons via sqrt stretch
    cy, cx = out_sz / 2.0, out_sz / 2.0
    yy, xx = np.mgrid[0:out_sz, 0:out_sz]
    rr = np.hypot(xx - cx, yy - cy)
    peak_v = max(float(le.max()), float(ll.max()), 1e-6)
    mask = (rr >= 8.0) & (rr <= out_sz * 0.46) & ((le > 0.004 * peak_v) | (ll > 0.004 * peak_v))
    if np.sum(mask) < 30:
        mask = (rr >= 4.0) & ((le > 0.01 * peak_v) | (ll > 0.01 * peak_v))

    le_s = np.sqrt(np.maximum(le, 0.0))
    ll_s = np.sqrt(np.maximum(ll, 0.0))

    best_ang = 0.0
    best_corr = -1.0
    # Coarse search -5 .. +5 deg
    for ang in np.linspace(-5.0, 5.0, 201):
        rad = math.radians(float(ang))
        c, s = math.cos(rad), math.sin(rad)
        # Rotate ll_s by +ang around center: sample at inverse rotation
        yr = cy + s * (xx - cx) + c * (yy - cy)
        xr = cx + c * (xx - cx) - s * (yy - cy)
        ll_rot = _sample_bilinear(ll_s, yr, xr)
        corr = float(np.corrcoef(le_s[mask], ll_rot[mask])[0, 1])
        if corr > best_corr:
            best_corr = corr
            best_ang = float(ang)

    # Fine search +/- 0.25 deg
    for ang in np.linspace(best_ang - 0.25, best_ang + 0.25, 51):
        rad = math.radians(float(ang))
        c, s = math.cos(rad), math.sin(rad)
        yr = cy + s * (xx - cx) + c * (yy - cy)
        xr = cx + c * (xx - cx) - s * (yy - cy)
        ll_rot = _sample_bilinear(ll_s, yr, xr)
        corr = float(np.corrcoef(le_s[mask], ll_rot[mask])[0, 1])
        if corr > best_corr:
            best_corr = corr
            best_ang = float(ang)

    # Notice: in drizzle.py forward rotation:
    #   x_rot = cos(th)*dx - sin(th)*dy, y_rot = sin(th)*dx + cos(th)*dy
    # Since `ll_rot(y, x) = ll(y_inv, x_inv)` rotated `ll` by `+best_ang` to match `le`,
    # frame `late` needs `+best_ang` relative to `early`!
    t_early = float(np.mean(dataset.timestamps_sec[early_idx]))
    t_late = float(np.mean(dataset.timestamps_sec[late_idx]))
    dt_min = max((t_late - t_early) / 60.0, 1e-6)
    rate_deg_per_min = best_ang / dt_min
    total_deg = rate_deg_per_min * (duration / 60.0)

    if progress_cb:
        progress_cb(100, f"测算场旋速率: {rate_deg_per_min:+.3f}°/min (全程 {total_deg:+.3f}°)")

    return DerotationEstimate(
        rate_deg_per_min=float(rate_deg_per_min),
        total_deg=float(total_deg),
        duration_sec=duration,
        correlation=best_corr,
        method="自动图像相关性测算",
    )
