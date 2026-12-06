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

MAX_AUTOMATIC_RATE_DEG_PER_MIN = 15.0


@dataclass
class DerotationEstimate:
    rate_deg_per_min: float
    total_deg: float
    duration_sec: float
    correlation: float
    method: str
    usable: bool = True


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


def _lunar_rotation_stack(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    indices: np.ndarray,
    is_color: bool,
    size: int,
    cancel_flag: Optional[Callable[[], bool]],
) -> tuple[np.ndarray, np.ndarray]:
    """Stack a bounded full-field view using only global translation, leaving rotation measurable."""
    h, w = dataset.crop_h, dataset.crop_w
    raw_step = max(0.5, max(h, w) / (0.86 * size))
    bin_size = max(1, int(raw_step))
    if is_color:
        bin_size = max(2, (bin_size // 2) * 2)  # Average complete CFA cells.
    bh, bw = h // bin_size, w // bin_size
    if min(bh, bw) < 2:
        bin_size = 2 if is_color else 1
        bh, bw = h // bin_size, w // bin_size
    offset = (np.arange(size) - size / 2) * (raw_step / bin_size)
    bin_center = (bin_size - 1) / 2.0
    acc = np.zeros((size, size), dtype=np.float64)
    coverage = np.zeros((size, size), dtype=np.int32)
    for k in indices:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        raw = dataset.crops[k, :bh * bin_size, :bw * bin_size]
        plane = raw.reshape(bh, bin_size, bw, bin_size).mean(axis=(1, 3), dtype=np.float32)
        cx, cy = align_res.shifts_xy[k] - dataset.origins[k]
        y = offset[:, None] + (cy - bin_center) / bin_size
        x = offset[None, :] + (cx - bin_center) / bin_size
        valid = (y >= 0) & (y <= bh - 1) & (x >= 0) & (x <= bw - 1)
        if not np.any(valid):
            continue
        image = _sample_bilinear(plane, y, x) / max(float(align_res.alphas[k]), 1e-3)
        acc[valid] += image[valid]
        coverage += valid
    valid = coverage > 0
    if np.any(valid):
        acc[valid] /= coverage[valid]
        acc[valid] -= float(np.percentile(acc[valid], 10))
    return acc, valid


def estimate_field_rotation(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    is_color: bool,
    bayer_pattern: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> DerotationEstimate:
    """
    Measure actual Alt-Az field rotation directly from early vs late sub-stacks.
    Returns DerotationEstimate with rate_deg_per_min matching core/drizzle.py sign convention.
    """
    is_color = is_color and dataset.rgb_crops is None
    inc_idx = np.where(dataset.included)[0]
    if not align_res.covers_frames(inc_idx):
        raise ValueError("有恢复的帧尚未配准，请重新配准")
    if inc_idx.size < 16:
        return DerotationEstimate(0.0, 0.0, 0.0, 1.0, "帧数不足，跳过场旋测算", usable=False)

    ts = dataset.timestamps_sec[inc_idx]
    duration = float(ts.max() - ts.min())
    if duration < 2.0:
        return DerotationEstimate(0.0, 0.0, duration, 1.0, "拍摄时长 < 2s，无需消场旋", usable=False)

    if progress_cb:
        progress_cb(15, "分段重建首/尾子堆栈以测算实际场旋...")

    order_t = inc_idx[np.argsort(ts)]
    q_n = max(8, len(order_t) // 4)
    early_idx = order_t[:q_n]
    late_idx = order_t[-q_n:]

    out_sz = 256
    is_lunar = align_res.lunar_ap is not None
    if is_lunar:
        # Keep the sample centered in each temporal window even for long sequences.
        if q_n > 24:
            positions = np.rint(np.linspace(0, q_n - 1, 24)).astype(int)
            early_idx, late_idx = early_idx[positions], late_idx[positions]
        le, valid_e = _lunar_rotation_stack(dataset, align_res, early_idx, is_color, out_sz, cancel_flag)
        ll, valid_l = _lunar_rotation_stack(dataset, align_res, late_idx, is_color, out_sz, cancel_flag)
    else:
        stacks = [run_drizzle(
            dataset, align_res, indices, is_color, bayer_pattern,
            scale=2.0, out_size=out_sz, kernel="gaussian", param=0.45,
            use_flux_norm=True, use_quality_weights=False, use_rgb_align=is_color, cancel_flag=cancel_flag,
        ).image_0to1 for indices in (early_idx, late_idx)]
        le, ll = [image.mean(axis=-1) if image.ndim == 3 else image for image in stacks]
        valid_e = valid_l = np.ones(le.shape, dtype=bool)

    t_early = float(np.mean(dataset.timestamps_sec[early_idx]))
    t_late = float(np.mean(dataset.timestamps_sec[late_idx]))
    dt_min = (t_late - t_early) / 60.0
    if dt_min <= 0:
        return DerotationEstimate(0.0, 0.0, duration, 0.0, "首尾堆栈时间跨度不足，跳过场旋测算", usable=False)
    maximum_angle = min(180.0, MAX_AUTOMATIC_RATE_DEG_PER_MIN * dt_min)

    if progress_cb:
        progress_cb(65, "拟合首尾帧旋转角度...")

    # Mask out central core (rotation insensitive) and emphasize rings/outer features + faint moons via sqrt stretch
    cy, cx = out_sz / 2.0, out_sz / 2.0
    yy, xx = np.mgrid[0:out_sz, 0:out_sz]
    rr = np.hypot(xx - cx, yy - cy)
    peak_v = max(float(le.max()), float(ll.max()), 1e-6)
    mask = valid_e & (rr >= 8.0) & (rr <= out_sz * 0.46) & ((le > 0.004 * peak_v) | (ll > 0.004 * peak_v))
    if np.sum(mask) < 30:
        mask = valid_e & (rr >= 4.0) & ((le > 0.01 * peak_v) | (ll > 0.01 * peak_v))

    le_s = np.sqrt(np.maximum(le, 0.0))
    ll_s = np.sqrt(np.maximum(ll, 0.0))

    y_points, x_points = yy[mask] - cy, xx[mask] - cx
    early_values = le_s[mask]

    def samples(ang: float, dx: float, dy: float) -> tuple:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        rad = math.radians(float(ang))
        c, s = math.cos(rad), math.sin(rad)
        yr = cy + s * x_points + c * y_points + dy
        xr = cx + c * x_points - s * y_points + dx
        if is_lunar:
            inside = (yr >= 0) & (yr <= ll_s.shape[0] - 1) & (xr >= 0) & (xr <= ll_s.shape[1] - 1)
            common = inside & (_sample_bilinear(valid_l, yr, xr) > 0.999)
            return early_values[common], _sample_bilinear(ll_s, yr[common], xr[common]), yr[common], xr[common]
        return early_values, _sample_bilinear(ll_s, yr, xr), yr, xr

    def angle_score(ang: float, dx: float = 0.0, dy: float = 0.0) -> float:
        a, b, _, _ = samples(ang, dx, dy)
        if a.size < 30:
            return -math.inf
        a, b = a - a.mean(), b - b.mean()
        norm = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
        return float(np.sum(a * b)) / norm if norm > 1e-12 else -math.inf

    best_ang, best_corr = 0.0, -math.inf
    search_angle = min(5.0, maximum_angle)
    while True:
        intervals = max(20, math.ceil(2 * search_angle / (0.05 if search_angle <= 5 else 0.2)))
        for ang in np.linspace(-search_angle, search_angle, intervals + 1):
            corr = angle_score(float(ang))
            if corr > best_corr:
                best_ang, best_corr = float(ang), corr
        if search_angle >= maximum_angle or search_angle - abs(best_ang) > 2 * search_angle / intervals:
            break
        search_angle = min(2 * search_angle, maximum_angle)
    if not math.isfinite(best_corr):
        return DerotationEstimate(0.0, 0.0, duration, 0.0, "首尾堆栈的共同纹理不足，跳过场旋测算", usable=False)
    for ang in np.linspace(max(-maximum_angle, best_ang - 0.25), min(maximum_angle, best_ang + 0.25), 51):
        corr = angle_score(float(ang))
        if corr > best_corr:
            best_ang, best_corr = float(ang), corr

    if is_lunar:
        # Translation estimates from rotating terrain can shift the two stack centers slightly.
        # A local rigid fit lets the angle move independently of that residual translation.
        gy, gx = np.gradient(ll_s)
        dx = dy = 0.0
        for _ in range(10):
            a, b, yr, xr = samples(best_ang, dx, dy)
            if a.size < 30:
                break
            b0 = b - b.mean()
            denom = float(b0 @ b0)
            if denom <= 1e-12:
                break
            gain = float((a - a.mean()) @ b0) / denom
            residual = (a - a.mean()) - gain * b0
            grad_x = gain * _sample_bilinear(gx, yr, xr)
            grad_y = gain * _sample_bilinear(gy, yr, xr)
            grad_angle = grad_y * (xr - cx - dx) - grad_x * (yr - cy - dy)
            jacobian = np.column_stack((grad_angle, grad_x, grad_y, b0, np.ones_like(b)))
            update = np.linalg.lstsq(jacobian, residual, rcond=None)[0][:3]
            da = float(np.clip(math.degrees(update[0]), -0.75, 0.75))
            tx, ty = np.clip(update[1:], -2.0, 2.0)
            improved = False
            for step in (1.0, 0.5, 0.25):
                trial_ang = float(np.clip(best_ang + step * da, -maximum_angle, maximum_angle))
                trial_dx, trial_dy = float(dx + step * tx), float(dy + step * ty)
                corr = angle_score(trial_ang, trial_dx, trial_dy)
                if corr > best_corr + 1e-10:
                    best_ang, best_corr, dx, dy = trial_ang, corr, trial_dx, trial_dy
                    improved = True
                    break
            if not improved or max(abs(da), abs(tx), abs(ty)) < 1e-3:
                break

    if abs(best_ang) >= maximum_angle - 1e-6:
        return DerotationEstimate(0.0, 0.0, duration, best_corr, "场旋估值到达自动搜索上限，请使用手动速率", usable=False)

    # The angle maps early coordinates into the late stack. Drizzle applies the opposite forward rotation.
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
