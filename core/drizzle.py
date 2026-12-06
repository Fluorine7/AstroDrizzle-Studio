"""Unified 2D Bayer / Mono Drizzle engine supporting Square & Gaussian kernels, RGB dispersion, and Alt-Az derotation."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .extractor import ExtractedDataset
from .io_formats import bayer_channel_slices
from .lunar_sampling import LunarAPSelection, LunarSamplingPlan, build_lunar_sampling_plan, lunar_sampling_key
from .registration import AlignmentResult, LunarAPData, _gaussian_blur_3d, subtract_bg_crop
from .sky import border_connected

warnings.filterwarnings("ignore", category=RuntimeWarning)

_GAUSSIAN_TRUNCATION = 2.5


@dataclass
class DrizzleResult:
    image_0to1: np.ndarray     # TOP-DOWN float64 normalized to [0, 1] (H, W, 3) for color or (H, W) for mono
    weight_map: np.ndarray     # (H, W, 3) or (H, W)
    weight_stats: dict         # summary min/mean/CV/zeros
    est_fwhm_px: float         # empirical PSF FWHM in output drizzled pixels (for BXT recommendation)
    used_frames: int
    scale: float
    out_size: int
    kernel: str
    param: float
    is_color: bool
    est_fwhm_method: str = "edge_esf"
    est_fwhm_detail: str = ""
    out_h: int = 0
    out_w: int = 0
    transit_detail_frames: int = 0
    keep_pct: int = 0

    def __post_init__(self) -> None:
        if self.out_h <= 0:
            self.out_h = self.image_0to1.shape[0]
        if self.out_w <= 0:
            self.out_w = self.image_0to1.shape[1]


@dataclass
class KernelRecommendation:
    kernel: str
    param: float
    est_cv: float
    min_rel_weight: float
    reason: str


@dataclass
class KeepRecommendation:
    keep_pct: int          # recommended integer keep percentage (5..100)
    est_frames: int        # kept frame count (global or per-AP in lunar mode)
    est_param: float       # predicted Drizzle kernel parameter at this keep_pct
    reason: str            # concise Chinese explanation


def _kernel_candidates(kernel: str, is_color: bool, scale: float) -> list[float]:
    if kernel == "gaussian":
        floor = 0.35 if is_color and scale >= 1.8 else 0.30
        if scale >= 2.5:
            floor = max(floor, 0.40 if is_color else 0.35)
        widths = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.95)
    else:
        floor = 0.60 if is_color and scale >= 1.8 else 0.55
        if scale >= 2.5:
            floor = max(floor, 0.75)
        widths = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.15)
    return [width for width in widths if width >= floor]


def _quality_frame_weights(scores: np.ndarray) -> np.ndarray:
    return np.clip(1.0 + 0.35 * (scores - float(np.median(scores))), 0.4, 1.8)


def recommend_drizzle_params(
    shifts_xy: np.ndarray,
    selected_indices: np.ndarray,
    is_color: bool,
    scale: float = 2.0,
    preferred_kernel: Optional[str] = None,
    *,
    prefer_sharpness: bool = False,
    prefer_transit_sharpness: bool = False,
    quality_scores: Optional[np.ndarray] = None,
) -> KernelRecommendation:
    """
    Simulate periodic unit-cell subpixel phase coverage across the selected frames' actual
    shifts (period P=2.0 raw px for Bayer R/B sub-grid, P=1.0 for Mono) and recommend the
    tightest kernel parameter that avoids holes and keeps weight-map CV well-behaved.
    For an unrotated lunar stack, prefer a tighter Gaussian while requiring substantial minimum coverage.
    For equal-weight, unrotated transits, also consider the weakest phase's effective frame count.
    When provided, quality_scores contains the per-frame scores used by weighted projection.
    """
    idx_arr = np.asarray(selected_indices, dtype=np.int32)
    if idx_arr.size == 0:
        k_def = preferred_kernel or "gaussian"
        p_def = 0.45 if k_def == "gaussian" else 0.90
        return KernelRecommendation(k_def, p_def, 0.0, 1.0, "无有效帧，使用默认参数")

    frame_weights = None if quality_scores is None else _quality_frame_weights(quality_scores[idx_arr])
    if idx_arr.size > 600:
        sample = np.linspace(0, idx_arr.size - 1, 600, dtype=int)
        sub_idx = idx_arr[sample]
        if frame_weights is not None:
            frame_weights = frame_weights[sample]
    else:
        sub_idx = idx_arr

    period = 2.0 if is_color else 1.0
    px = np.mod(shifts_xy[sub_idx, 0], period)
    py = np.mod(shifts_xy[sub_idx, 1], period)

    # Oversampled phase grid across one unit cell [0, P) x [0, P)
    m_grid = max(4, min(16, int(round(period * scale * 2.0))))
    cell_step = period / m_grid
    u = (np.arange(m_grid, dtype=np.float64) + 0.5) * cell_step  # (M,)
    v = (np.arange(m_grid, dtype=np.float64) + 0.5) * cell_step  # (M,)
    dx0 = ((u[:, None] - px[None, :] + 0.5 * period) % period) - 0.5 * period
    dy0 = ((v[:, None] - py[None, :] + 0.5 * period) % period) - 0.5 * period

    def eval_gaussian(sigma: float) -> Tuple[float, float, float, float]:
        limit = _GAUSSIAN_TRUNCATION * sigma
        inv_2s2 = 0.5 / (sigma * sigma)
        wrap_r = int(math.ceil((limit + 0.5 * period) / period))
        ox, oy = np.zeros_like(dx0), np.zeros_like(dy0)
        for m in range(-wrap_r, wrap_r + 1):
            dx_m, dy_m = dx0 + m * period, dy0 + m * period
            ox += np.where(np.abs(dx_m) <= limit, np.exp(-dx_m * dx_m * inv_2s2), 0.0)
            oy += np.where(np.abs(dy_m) <= limit, np.exp(-dy_m * dy_m * inv_2s2), 0.0)
        weighted_x = ox if frame_weights is None else ox * frame_weights
        w_acc = oy @ weighted_x.T
        mean_w = float(w_acc.mean())
        if mean_w <= 1e-12:
            return 9.99, 0.0, 0.0, 1.0
        cv = float(w_acc.std() / mean_w)
        min_rel = float(w_acc.min() / mean_w)
        min_effective_frames = 0.0
        if prefer_transit_sharpness and len(sub_idx) >= 12 and cv <= 0.20 and min_rel >= 0.60:
            # Each frame contributes a separable weight. (Sum w)^2 / sum(w^2)
            # counts equally weighted frames with the same noise variance at each phase.
            sum_squared_weights = np.square(oy) @ np.square(weighted_x).T
            min_effective_frames = float(np.min(np.square(w_acc) / sum_squared_weights))
        max_frame_share = (
            float(np.max((oy[:, None, :] * weighted_x[None, :, :]) / np.maximum(w_acc[:, :, None], 1e-18)))
            if (is_color and not prefer_sharpness)
            else 0.0
        )
        return cv, min_rel, min_effective_frames, max_frame_share

    def eval_square(pixfrac: float) -> Tuple[float, float]:
        half_drop = 0.5 * pixfrac
        half_out = 0.5 / max(scale, 0.5)
        wrap_r = int(math.ceil((half_drop + half_out + 0.5 * period) / period))
        ox = np.zeros((m_grid, len(px)), dtype=np.float64)
        oy = np.zeros((m_grid, len(py)), dtype=np.float64)
        for m in range(-wrap_r, wrap_r + 1):
            dx_m = dx0 + m * period
            dy_m = dy0 + m * period
            ox += np.maximum(0.0, np.minimum(half_drop, dx_m + half_out) - np.maximum(-half_drop, dx_m - half_out))
            oy += np.maximum(0.0, np.minimum(half_drop, dy_m + half_out) - np.maximum(-half_drop, dy_m - half_out))
        weighted_x = ox if frame_weights is None else ox * frame_weights
        w_acc = oy @ weighted_x.T
        mean_w = float(w_acc.mean())
        if mean_w <= 1e-12:
            return 9.99, 0.0
        return float(w_acc.std() / mean_w), float(w_acc.min() / mean_w)

    kernel = preferred_kernel if preferred_kernel in ("gaussian", "square") else "gaussian"
    n_frames = int(idx_arr.size)
    sensor_tag = "Bayer" if is_color else "Mono"
    candidates = _kernel_candidates(kernel, is_color, scale)

    if kernel == "gaussian":
        max_cv, min_weight = (0.30, 0.50) if prefer_sharpness else (0.13, 0.25)
        max_share_limit = max(0.17, 1.35 / max(1, len(sub_idx))) if (is_color and not prefer_sharpness) else 1.0
        transit_coverage = 0.0
        low_dither = True
        single_frame_guarded = False
        chosen_max_share = 1.0
        for chosen_p in candidates:
            chosen_cv, chosen_min, effective_frames, chosen_max_share = eval_gaussian(chosen_p)
            if chosen_min >= min_weight and chosen_cv <= max_cv:
                if chosen_max_share <= max_share_limit:
                    low_dither = False
                    break
                single_frame_guarded = True
            elif effective_frames >= 12.0 and chosen_max_share <= max_share_limit:
                transit_coverage = effective_frames
                low_dither = False
                break
        if chosen_min <= 1e-12:
            note = "相位覆盖不足 · 预计有空洞"
        elif prefer_sharpness and not low_dither:
            note = f"月面锐度优先 · 预计最低权重为平均值的 {chosen_min:.0%}"
        elif transit_coverage:
            note = f"凌过锐度优先 · 最低等效覆盖约 {transit_coverage:.1f} 帧"
        elif single_frame_guarded and not low_dither:
            note = f"少帧抗网格 · 单帧权重占比最高约 {chosen_max_share:.1%}"
        elif chosen_max_share > max_share_limit:
            note = f"单帧权重占比最高约 {chosen_max_share:.1%}，高于 {max_share_limit:.1%}"
        elif low_dither and chosen_min < 0.05:
            note = "亚像素抖动较少，已加大 σ 防空洞"
        else:
            note = "预计无空洞 · 平滑抗网格"
        reason = f"推荐 Gaussian σ={chosen_p:.2f} ({n_frames}帧 {sensor_tag} {scale:.1f}× · 预计 CV={chosen_cv:.2f} · {note})"
        return KernelRecommendation("gaussian", float(chosen_p), chosen_cv, chosen_min, reason)
    else:
        chosen_p = candidates[-1]
        chosen_cv, chosen_min = eval_square(chosen_p)
        low_dither = True
        for p in candidates:
            cv, min_rel = eval_square(p)
            if min_rel >= 0.20 and cv <= 0.21:
                chosen_p, chosen_cv, chosen_min = p, cv, min_rel
                low_dither = False
                break
        if chosen_min <= 1e-12:
            note = "相位覆盖不足 · 预计有空洞"
        elif low_dither and chosen_min < 0.05:
            note = "亚像素抖动较少，已加大 pixfrac 防空洞"
        else:
            note = "预计无空洞 · 高锐度重叠"
        reason = f"推荐 Square pixfrac={chosen_p:.2f} ({n_frames}帧 {sensor_tag} {scale:.1f}× · 预计 CV={chosen_cv:.2f} · {note})"
        return KernelRecommendation("square", float(chosen_p), chosen_cv, chosen_min, reason)


def _ap_projection_geometry(
    plan: LunarSamplingPlan, ap: LunarAPSelection,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Get observed bounds and the projected bounds of each channel's sample centers."""
    sensor = np.array(plan.crop_hw[::-1])
    first = np.maximum(ap.origins_xy, 0)
    last = np.minimum(ap.origins_xy + plan.ap_size, sensor) - 1
    angles = np.deg2rad(plan.angles_deg[ap.indices]) if plan.has_rotation else np.zeros(len(ap.indices))
    c, s = np.cos(angles), np.sin(angles)
    channel_scale = plan.channel_scales[:, None, None]
    offsets = plan.channel_offsets_xy[:, ap.indices]
    corrected = (0.5 * (first + last) - offsets) / channel_scale - ap.centers_xy + ap.offset_xy
    sx, sy = np.moveaxis(corrected, -1, 0)
    hx, hy = np.moveaxis(0.5 * (last - first) / channel_scale, -1, 0)
    center = np.stack((c * sx - s * sy, s * sx + c * sy), axis=-1)
    extent = np.stack((np.abs(c) * hx + np.abs(s) * hy, np.abs(s) * hx + np.abs(c) * hy), axis=-1)
    return first, last, c, s, center - extent, center + extent


def _transformed_ap_has_holes(
    plan: LunarSamplingPlan, ap: LunarAPSelection, out_hw: tuple[int, int], kernel: str, param: float,
    cancel_flag: Optional[Callable[[], bool]],
) -> bool:
    """Check real output-pixel centers against the corrected CFA lattices."""
    first, last, cs, sn, lower, upper = _ap_projection_geometry(plan, ap)
    out_wh = np.array(out_hw[::-1])
    out_center = out_wh / 2
    scale = plan.scale
    if plan.is_color:
        bayer = bayer_channel_slices(plan.bayer_pattern)
        sites = np.array([bayer[name][::-1] for name in ("R", "B")])
        channels = [0, 2]
        pitch = 2
    else:
        sites = np.zeros((1, 2), dtype=int)
        channels = [0]
        pitch = 1
    channel_scales = plan.channel_scales[channels]
    offsets = plan.channel_offsets_xy[channels][:, ap.indices]
    magnification = channel_scales[:, None, None]

    # Only test pixels reached by an observed AP interior. The margin guarantees that
    # each checked color has neighboring samples on its own lattice in at least one frame.
    interior_first = ((first + pitch / 2 - offsets) / magnification).max(axis=0)
    interior_last = ((last - pitch / 2 - offsets) / magnification).min(axis=0)
    x0, y0 = np.maximum(0, np.floor(lower.min(axis=(0, 1)) * scale + out_center)).astype(int)
    x1, y1 = np.minimum(out_wh, np.ceil(upper.max(axis=(0, 1)) * scale + out_center) + 1).astype(int)
    if x1 <= x0 or y1 <= y0:
        return False

    first_site = first[:, None, :] + (sites - first[:, None, :]) % pitch
    last_site = last[:, None, :] - (last[:, None, :] - sites) % pitch
    centers = ap.centers_xy - ap.offset_xy
    square = kernel == "square"
    half_out_raw = 0.5 * channel_scales / scale
    support = _GAUSSIAN_TRUNCATION * param - 1e-10
    rows_per_tile = max(1, 65536 // (x1 - x0))

    for start in range(y0, y1, rows_per_tile):
        yy, xx = np.mgrid[start:min(start + rows_per_tile, y1), x0:x1]
        x, y = (xx.ravel() - out_center[0]) / scale, (yy.ravel() - out_center[1]) / scale
        remaining = np.ones((len(sites), x.size), dtype=bool)
        interior = np.zeros(x.size, dtype=bool)
        for j, (c, s) in enumerate(zip(cs, sn)):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            active = np.flatnonzero(remaining.any(axis=0))
            if not active.size:
                break
            xi, yi = x[active], y[active]
            green_x = c * xi + s * yi + centers[j, 0]
            green_y = -s * xi + c * yi + centers[j, 1]
            lo, hi = interior_first[j], interior_last[j]
            inside = (green_x >= lo[0]) & (green_x <= hi[0]) & (green_y >= lo[1]) & (green_y <= hi[1])
            interior[active] |= inside
            axis_extent = abs(c) + abs(s)
            if not square and support >= pitch / 2 * axis_extent:
                remaining[:, active[inside]] = False
            # On a square drop the four separating axes give the same support as
            # polygon clipping. A near-touching drop is treated conservatively.
            for color, site in enumerate(sites):
                check = remaining[color, active]
                if not np.any(check) or np.any(first_site[j, color] > last_site[j, color]):
                    continue
                factor = channel_scales[color]
                dx0, dy0 = offsets[color, j]
                px, py = green_x[check] * factor + dx0, green_y[check] * factor + dy0
                half_out = half_out_raw[color]
                projected_limit = param / 2 * axis_extent + half_out - 1e-4 if square else support
                raw_limit = param / 2 + half_out * axis_extent - 1e-4
                lx, ly = first_site[j, color]
                ux, uy = last_site[j, color]
                x_left = np.floor((px - site[0]) / pitch) * pitch + site[0]
                y_top = np.floor((py - site[1]) / pitch) * pitch + site[1]
                found = np.zeros(px.size, dtype=bool)
                for x_site in (x_left, x_left + pitch):
                    dx = np.clip(x_site, lx, ux) - px
                    for y_site in (y_top, y_top + pitch):
                        dy = np.clip(y_site, ly, uy) - py
                        overlap = (np.abs(c * dx - s * dy) <= projected_limit) & (np.abs(s * dx + c * dy) <= projected_limit)
                        if square:
                            overlap &= (np.abs(dx) <= raw_limit) & (np.abs(dy) <= raw_limit)
                        found |= overlap
                remaining[color, active[check][found]] = False
        if np.any(interior & remaining.any(axis=0)):
            return True
    return False


def recommend_lunar_drizzle_params(
    plan: LunarSamplingPlan, preferred_kernel: Optional[str] = None, *, out_hw: Optional[tuple[int, int]] = None,
    verify_coverage: bool = True,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> KernelRecommendation:
    """Recommend a width for selected APs that can reach the actual output canvas."""
    kernel = "square" if preferred_kernel == "square" else "gaussian"
    if out_hw is None:
        out_hw = tuple(max(64, int(round(length * plan.scale)) // 2 * 2) for length in plan.crop_hw)
    candidates = _kernel_candidates(kernel, plan.is_color, plan.scale)
    if kernel == "square" and plan.requires_coverage_check:
        candidates += [1.30, 1.50]
    out_half = np.array(out_hw[::-1]) / (2 * plan.scale)
    max_param = candidates[-1]
    max_drop = max_param / float(plan.channel_scales.min())
    padding = (_GAUSSIAN_TRUNCATION * max_drop if kernel == "gaussian"
               else math.sqrt(2) * max_drop / 2 + .5 / plan.scale)
    contributing = []
    for ap in plan.aps:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        if not ap.indices.size:
            continue
        _, _, _, _, lower, upper = _ap_projection_geometry(plan, ap)
        if np.any(np.all((lower <= out_half + padding) & (upper >= -out_half - padding), axis=-1)):
            contributing.append(ap)
    aps = [ap for ap in contributing if not ap.is_sky] or contributing
    if not aps:
        return KernelRecommendation(kernel, 0.45 if kernel == "gaussian" else 0.90, 0.0, 0.0, "没有可用的 AP 帧")

    period = 2.0 if plan.is_color else 1.0
    # A fine periodic histogram counts every selected frame. FFT convolution avoids
    # a separate per-frame evaluation at every grid point for each proposed width.
    grid = 32
    colors = 2 if plan.is_color else 1
    hist = np.zeros((len(aps), colors, grid, grid), dtype=np.float32)
    color_indices = np.arange(colors)[:, None]
    phase_scales = plan.channel_scales[::2] if plan.is_color else plan.channel_scales
    half_out = 0.5 * phase_scales[:, None] / plan.scale
    for m, ap in enumerate(aps):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        cells = np.floor(ap.phases_xy * (grid / period) + 0.5).astype(np.intp) % grid
        np.add.at(hist[m], (color_indices, cells[:, :, 1], cells[:, :, 0]), ap.weights)
    spectra = np.fft.rfft2(hist, axes=(-2, -1))
    del hist

    positions = (np.arange(grid) / grid + 0.5) % 1 - 0.5
    centered = positions * period
    if kernel == "gaussian":
        max_cv, min_weight = (0.13, 0.25) if plan.has_rotation else (0.30, 0.50)
    else:
        max_cv, min_weight = 0.21, 0.20

    def evaluate(param: float) -> tuple[int, float, float, float]:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        limit = _GAUSSIAN_TRUNCATION * param if kernel == "gaussian" else 0.5 * param + float(half_out.max())
        wraps = math.ceil((limit + period / 2) / period)
        axis_kernel = np.zeros((colors, grid), dtype=np.float32)
        for offset in range(-wraps, wraps + 1):
            delta = centered + offset * period
            if kernel == "gaussian":
                axis_kernel += np.where(np.abs(delta) <= limit, np.exp(-0.5 * (delta / param)**2), 0.0)
            else:
                half_drop = param / 2
                axis_kernel += np.maximum(
                    0.0, np.minimum(half_drop, delta + half_out) - np.maximum(-half_drop, delta - half_out),
                )
        response = np.fft.fft(axis_kernel)[:, :, None] * np.fft.rfft(axis_kernel)[:, None, :]
        minima, cvs = np.empty(len(aps)), np.empty(len(aps))
        for start in range(0, len(aps), 64):
            end = min(start + 64, len(aps))
            weights = np.fft.irfft2(spectra[start:end] * response, s=(grid, grid), axes=(-2, -1))
            mean = np.maximum(weights.mean(axis=(-2, -1)), 1e-12)
            minima[start:end] = np.maximum(0, weights.min(axis=(-2, -1)) / mean).min(axis=1)
            cvs[start:end] = (weights.std(axis=(-2, -1)) / mean).max(axis=1)
        holes = int(np.count_nonzero(minima < 1e-6))
        weak, cv90 = float(np.percentile(minima, 10)), float(np.percentile(cvs, 90))
        worst = float(minima.min())
        return holes, weak, cv90, worst

    best = None
    for param in candidates:
        holes, weak, cv90, worst = evaluate(param)
        # Weight uniformity is estimated on the periodized phase grid.
        score = (holes, cv90, -weak, param)
        if best is None or score < best[0]:
            best = (score, param, cv90, worst, holes)
        if holes == 0 and weak >= min_weight and cv90 <= max_cv:
            best = (score, param, cv90, worst, holes)
            break

    assert best is not None
    _, param, cv90, minimum, holes = best
    name = "Gaussian σ" if kernel == "gaussian" else "Square pixfrac"
    channels = "R/B" if plan.is_color else "Mono"
    coverage = f"{holes} 块可能有空洞" if holes else "内部预计无空洞"
    if verify_coverage and plan.requires_coverage_check:
        # The phase grid proposes a width. Validate it on the actual transformed lattices.
        def has_holes(width: float) -> bool:
            return any(_transformed_ap_has_holes(plan, ap, out_hw, kernel, width, cancel_flag) for ap in aps)

        actual_holes = has_holes(param)
        if actual_holes and param < max_param:
            lo, hi = candidates.index(param), len(candidates) - 1
            actual_holes = has_holes(max_param)
            if not actual_holes:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if has_holes(candidates[mid]):
                        lo = mid
                    else:
                        hi = mid
            param = candidates[hi]
            _, _, cv90, minimum = evaluate(param)
        transform = "消旋后" if plan.has_rotation else "色差校正后"
        coverage = f"{transform} AP 内区" + ("检出空洞" if actual_holes else "覆盖通过")
        if actual_holes and kernel == "square":
            coverage += "，可尝试 Gaussian"
        if actual_holes:
            minimum = 0.0
    reason = f"推荐 {name}={param:.2f} · {len(aps)} 个 AP 的 {channels} 相位估算 · {coverage} · 相位 CV P90={cv90:.2f}"
    return KernelRecommendation(kernel, param, cv90, minimum, reason)


def recommend_keep_pct(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    is_color: bool,
    bayer_pattern: str,
    scale: float = 2.0,
    preferred_kernel: Optional[str] = None,
    *,
    use_quality_weights: bool = False,
    use_rgb_align: bool = True,
    derot_rate_deg_per_min: float = 0.0,
    epoch_offset_deg: float = 0.0,
    out_hw: Optional[tuple[int, int]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> KeepRecommendation:
    """
    Recommend an optimal stacking keep percentage coupling the quality curve and
    predicted Drizzle kernel tightness (so low keep% won't silently force an overly wide sigma).
    """
    kernel = preferred_kernel if preferred_kernel in ("gaussian", "square") else "gaussian"
    p_lbl = "σ" if kernel == "gaussian" else "pixfrac"
    default_param = 0.45 if kernel == "gaussian" else 0.90
    valid_idx = np.flatnonzero(dataset.included)
    n_valid = int(valid_idx.size)
    if n_valid == 0:
        return KeepRecommendation(50, 0, default_param, "无有效帧，使用默认 50%")

    def _candidate_progress(step: int, steps: int) -> None:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        if progress_cb is not None:
            progress_cb(int(100 * step / steps), f"正在评估保留比例（{step + 1}/{steps}）…")

    def _clean_cutoff(q_desc: np.ndarray) -> tuple[int, int]:
        available = len(q_desc)
        clean_n = int(np.count_nonzero(q_desc >= -1.25))
        max_clean_n = max(int(math.ceil(0.50 * available)), clean_n)
        max_clean_pct = max(5, min(100, int(round(100.0 * max_clean_n / available))))
        return max_clean_n, max_clean_pct

    def _select_balanced_candidate(
        cands: list[tuple[int, int, float, float, float]],
        q_desc: np.ndarray,
        n_target: int,
        pref_min: int,
    ) -> tuple[int, int, float, float, float]:
        q_hi = float(np.percentile(q_desc, 95))
        q_lo = float(np.percentile(q_desc, 5))
        span = max(q_hi - q_lo, 1e-9)
        q_norm = np.clip((q_desc - q_lo) / span, 0.0, 1.1)

        sharp_cands = [c for c in cands if c[4] >= -0.35] or cands
        eligible = [c for c in sharp_cands if c[1] >= pref_min] or sharp_cands
        best_param = min(c[2] for c in eligible)

        best_key: tuple[float, int] | None = None
        best_cand = eligible[0]
        for cand in eligible:
            pct, n_keep, param, cv, _cut_q = cand
            mean_qn = float(q_norm[:n_keep].mean())
            cut_qn = float(q_norm[min(n_keep - 1, len(q_norm) - 1)])
            snr_f = math.sqrt(min(n_keep, n_target) / max(n_target, 1))
            cv_f = 1.0 / (1.0 + 0.55 * max(0.0, cv - 0.12))
            sharp_f = 0.25 + 0.75 * mean_qn
            knee_f = 1.0 if cut_qn >= 0.45 else max(0.45, 0.45 + (0.55 / 0.45) * cut_qn)
            kernel_f = 1.0 / (1.0 + 2.5 * max(0.0, param - best_param))
            score = snr_f * cv_f * sharp_f * knee_f * kernel_f
            key = (score, -pct)
            if best_key is None or key > best_key:
                best_key = key
                best_cand = cand
        return best_cand

    is_8bit = dataset.raw_max <= 255.5

    if align_res.lunar_ap is not None:
        lunar = align_res.lunar_ap
        ap_mask = lunar.has_texture if np.any(lunar.has_texture) else np.ones(len(lunar.ap_centers), dtype=bool)
        if lunar.is_sky is not None and np.any(ap_mask & ~lunar.is_sky):
            ap_mask = ap_mask & ~lunar.is_sky
        ap_indices = np.flatnonzero(ap_mask)
        if ap_indices.size > 120:
            ap_indices = ap_indices[np.linspace(0, ap_indices.size - 1, 120, dtype=int)]

        sub_lunar = replace(
            lunar,
            ap_centers=lunar.ap_centers[ap_indices],
            ap_shifts=lunar.ap_shifts[ap_indices],
            ap_quality=lunar.ap_quality[ap_indices],
            ap_valid=lunar.ap_valid[ap_indices],
            has_texture=lunar.has_texture[ap_indices],
            is_sky=lunar.is_sky[ap_indices] if lunar.is_sky is not None else None,
        )
        sub_align = replace(align_res, lunar_ap=sub_lunar)
        plan_args = (dataset, sub_align, valid_idx, is_color, bayer_pattern, scale)
        plan_options = dict(
            use_quality_weights=use_quality_weights, use_rgb_align=use_rgb_align,
            derot_rate_deg_per_min=derot_rate_deg_per_min, epoch_offset_deg=epoch_offset_deg,
            cancel_flag=cancel_flag,
        )
        full_plan = build_lunar_sampling_plan(*plan_args, **plan_options)
        visible = [(m, ap.indices) for m, ap in zip(ap_indices, full_plan.aps) if ap.indices.size]
        if not visible:
            return KeepRecommendation(50, 0, default_param, "所评估的 AP 没有可用帧，使用默认 50%")

        # Each AP has its own frame budget. Compare quality curves at the same local percentile.
        n_local = int(round(float(np.median([idx.size for _, idx in visible]))))
        percentiles = np.linspace(0.0, 1.0, n_local)
        curves = []
        for m, indices in visible:
            values = lunar.ap_quality[m, indices]
            finite = values[np.isfinite(values)]
            if not finite.size:
                continue
            med = float(np.median(finite))
            mad = float(np.median(np.abs(finite - med)))
            denom = max(1.4826 * mad, float(finite.std()), 1e-9)
            sorted_quality = np.sort((finite - med) / denom)[::-1]
            curves.append(np.interp(percentiles, np.linspace(0.0, 1.0, finite.size), sorted_quality))
        q_curve = np.median(np.vstack(curves), axis=0) if curves else np.zeros(n_local)
        max_clean_n, max_clean_pct = _clean_cutoff(q_curve)
        min_keep = min(max_clean_n, 20 if is_color else 10)
        raw_pcts = [p for p in (15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90) if p < max_clean_pct]
        raw_pcts.append(max_clean_pct)
        pcts = [p for p in raw_pcts if max(1, int(round(n_local * p / 100.0))) >= min_keep] or [max_clean_pct]

        cands: list[tuple[int, int, float, float, float]] = []
        for step, pct in enumerate(pcts):
            _candidate_progress(step, len(pcts))
            plan = full_plan if pct == 100 else build_lunar_sampling_plan(*plan_args, pct / 100.0, **plan_options)
            n_keep = int(round(float(np.median([ap.indices.size for ap in plan.aps if ap.indices.size]))))
            rec = recommend_lunar_drizzle_params(
                plan, kernel, out_hw=out_hw, verify_coverage=False, cancel_flag=cancel_flag,
            )
            cands.append((pct, n_keep, float(rec.param), float(rec.est_cv), float(q_curve[min(n_keep - 1, len(q_curve) - 1)])))

        n_target = 75 if (is_color and is_8bit) else (55 if is_color else (50 if is_8bit else 35))
        pref_min = min(max_clean_n, 36 if (is_color and is_8bit) else (28 if is_color else 16))
        chosen_pct, chosen_n, chosen_param, _, _ = _select_balanced_candidate(cands, q_curve, n_target, pref_min)
        reason = f"推荐保留 {chosen_pct}% (所评估 AP 入选帧数中位数 {chosen_n} · 兼顾锐度、信噪比与局部核 {p_lbl}={chosen_param:.2f})"
        return KeepRecommendation(int(chosen_pct), int(chosen_n), float(chosen_param), reason)

    order = valid_idx[np.argsort(align_res.quality_score[valid_idx])[::-1]]
    q_sorted = align_res.quality_score[order]
    max_clean_n, max_clean_pct = _clean_cutoff(q_sorted)
    is_small_or_transit = (n_valid <= 40) or (dataset.mode == "transit")

    if n_valid <= 40:
        start_k = max(min(max_clean_n, 8), int(round(0.50 * n_valid)))
        pcts = sorted({
            max(5, min(100, int(round(100.0 * k / n_valid))))
            for k in range(start_k, max_clean_n + 1)
        })
    else:
        min_keep = min(max_clean_n, 24 if is_color else 12)
        raw_pcts = [p for p in (10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90) if p <= max_clean_pct]
        if max_clean_pct not in raw_pcts:
            raw_pcts.append(max_clean_pct)
        pcts = [p for p in sorted(set(raw_pcts)) if max(1, min(n_valid, int(round(n_valid * p / 100.0)))) >= min_keep]
        if not pcts:
            pcts = [max_clean_pct]

    prefer_transit_sharpness = (
        dataset.mode == "transit"
        and not use_quality_weights
        and derot_rate_deg_per_min == 0.0
        and epoch_offset_deg == 0.0
    )
    cands = []
    quality_scores = align_res.quality_score if use_quality_weights else None
    for step, pct in enumerate(pcts):
        _candidate_progress(step, len(pcts))
        n_keep = max(1, min(n_valid, int(round(n_valid * pct / 100.0))))
        rec = recommend_drizzle_params(
            align_res.shifts_xy, order[:n_keep], is_color, scale, kernel,
            prefer_transit_sharpness=prefer_transit_sharpness, quality_scores=quality_scores,
        )
        cands.append((pct, n_keep, float(rec.param), float(rec.est_cv), float(q_sorted[n_keep - 1])))

    if is_small_or_transit:
        best_param = min(c[2] for c in cands)
        pool = [c for c in cands if c[2] <= best_param + 1e-6]
        good_pool = [c for c in pool if c[4] >= -1.0] or pool
        chosen_pct, chosen_n, chosen_param, _, _ = good_pool[-1]
        reason = f"推荐保留 {chosen_pct}% ({chosen_n}/{n_valid} 帧 · 剔除明显模糊帧并保持核 {p_lbl}={chosen_param:.2f})"
    else:
        n_target = 150 if (is_color and is_8bit) else (90 if is_color else 60)
        pref_min = min(max_clean_n, 48 if (is_color and is_8bit) else (40 if is_color else 20))
        chosen_pct, chosen_n, chosen_param, _, _ = _select_balanced_candidate(cands, q_sorted, n_target, pref_min)
        reason = f"推荐保留 {chosen_pct}% ({chosen_n}/{n_valid} 帧 · 兼顾锐度、信噪比与最紧核 {p_lbl}={chosen_param:.2f})"
    return KeepRecommendation(int(chosen_pct), int(chosen_n), float(chosen_param), reason)


def _fit_2d_gaussian_lm(patch: np.ndarray) -> Optional[dict]:
    """Fit an elliptical 2D Gaussian + constant background via pure-NumPy Levenberg-Marquardt."""
    h, w = patch.shape
    r = h // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64) - r
    rr = np.hypot(xx, yy)
    ann = (rr >= 0.70 * r) & (rr <= 0.98 * r)
    if not np.any(ann):
        return None
    bg = float(np.median(patch[ann]))
    amp = float(patch[r, r] - bg)
    if amp <= 0.0:
        return None

    sub = np.maximum(patch - bg, 0.0)
    m = (rr <= 0.65 * r) & (sub > 0.2 * amp)
    if int(np.sum(m)) < 4:
        return None
    wt = sub[m]
    wt_sum = float(wt.sum())
    if wt_sum <= 1e-18:
        return None
    x0 = float((xx[m] * wt).sum() / wt_sum)
    y0 = float((yy[m] * wt).sum() / wt_sum)
    sxx = max(0.3, float(((xx[m] - x0) ** 2 * wt).sum() / wt_sum))
    syy = max(0.3, float(((yy[m] - y0) ** 2 * wt).sum() / wt_sum))

    p = np.array([amp, bg, x0, y0, 1.0 / sxx, 0.0, 1.0 / syy], dtype=np.float64)
    y_flat = patch.ravel()
    xx_f, yy_f = xx.ravel(), yy.ravel()
    lam = 1e-3

    for _ in range(25):
        a_p, bg_p, x0_p, y0_p, c_a, c_b, c_c = p
        dx = xx_f - x0_p
        dy = yy_f - y0_p
        q = c_a * dx * dx + 2.0 * c_b * dx * dy + c_c * dy * dy
        e = np.exp(-0.5 * np.clip(q, -50.0, 50.0))
        model = a_p * e + bg_p
        res = y_flat - model
        cost = float(np.dot(res, res))

        ae = a_p * e
        jac = np.column_stack([
            e,
            np.ones_like(e),
            ae * (c_a * dx + c_b * dy),
            ae * (c_b * dx + c_c * dy),
            -0.5 * ae * dx * dx,
            -ae * dx * dy,
            -0.5 * ae * dy * dy,
        ])
        jtj = jac.T @ jac
        h_mat = jtj + lam * np.diag(np.maximum(np.diag(jtj), 1e-6))
        g_vec = jac.T @ res
        try:
            dp = np.linalg.solve(h_mat, g_vec)
        except np.linalg.LinAlgError:
            break

        p_new = p + dp
        if (
            p_new[0] <= 0.0
            or p_new[4] <= 1e-4
            or p_new[6] <= 1e-4
            or (p_new[4] * p_new[6] - p_new[5] ** 2) <= 1e-6
        ):
            lam *= 10.0
            continue

        dx2 = xx_f - p_new[2]
        dy2 = yy_f - p_new[3]
        q2 = p_new[4] * dx2 * dx2 + 2.0 * p_new[5] * dx2 * dy2 + p_new[6] * dy2 * dy2
        m2 = p_new[0] * np.exp(-0.5 * np.clip(q2, -50.0, 50.0)) + p_new[1]
        c2 = float(np.dot(y_flat - m2, y_flat - m2))
        if c2 < cost:
            p = p_new
            lam = max(lam * 0.3, 1e-7)
            if abs(cost - c2) / max(cost, 1e-18) < 1e-8:
                break
        else:
            lam *= 5.0

    a_p, bg_p, x0_p, y0_p, c_a, c_b, c_c = p
    dx = xx_f - x0_p
    dy = yy_f - y0_p
    model = a_p * np.exp(-0.5 * np.clip(c_a * dx * dx + 2.0 * c_b * dx * dy + c_c * dy * dy, -50.0, 50.0)) + bg_p
    ss_res = float(np.sum((y_flat - model) ** 2))
    ss_tot = float(np.sum((y_flat - y_flat.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-18)

    evals = np.linalg.eigvalsh(np.array([[c_a, c_b], [c_b, c_c]], dtype=np.float64))
    if evals[0] <= 0.0 or evals[1] <= 0.0:
        return None
    fwhm_maj = 2.354820045 / math.sqrt(float(evals[0]))
    fwhm_min = 2.354820045 / math.sqrt(float(evals[1]))
    return {
        "A": float(a_p),
        "bg": float(bg_p),
        "x0": float(x0_p),
        "y0": float(y0_p),
        "fwhm_maj": float(fwhm_maj),
        "fwhm_min": float(fwhm_min),
        "fwhm": float(math.sqrt(fwhm_maj * fwhm_min)),
        "r2": float(r2),
    }


def _detect_point_source_fwhm(
    L: np.ndarray, scale: float, origin_xy: Tuple[int, int] = (0, 0)
) -> Optional[Tuple[float, str]]:
    """Tier 1: detect isolated point sources (moons/stars) and fit elliptical 2D Gaussian FWHM."""
    h, w = L.shape
    margin = min(max(8, int(round(4.5 * scale))), min(h, w) // 6)
    r = min(max(6, int(round(4.5 * scale))), margin)
    if h < 2 * margin + 4 or w < 2 * margin + 4 or r < 4:
        return None

    L_in = L[margin : h - margin, margin : w - margin]
    bg_med = float(np.median(L_in))
    sigma_bg = 1.4826 * float(np.median(np.abs(L_in - bg_med)))
    if sigma_bg <= 1e-12:
        low = L_in[L_in <= np.percentile(L_in, 70)]
        sigma_bg = max(float(np.std(low)), 1e-9)
    pk_global = float(L_in.max())
    if pk_global <= bg_med:
        return None

    k = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    tmp = k[0] * np.pad(L, ((0, 0), (1, 1)), mode="edge")[:, :-2] + k[1] * L + k[2] * np.pad(L, ((0, 0), (1, 1)), mode="edge")[:, 2:]
    L_sm = k[0] * np.pad(tmp, ((1, 1), (0, 0)), mode="edge")[:-2, :] + k[1] * tmp + k[2] * np.pad(tmp, ((1, 1), (0, 0)), mode="edge")[2:, :]

    r_loc = min(margin, max(3, int(round(2.5 * scale))))
    thr = bg_med + max(10.0 * sigma_bg, 0.0012 * (pk_global - bg_med))
    cand = L_sm > thr
    cand[:margin, :] = False
    cand[h - margin :, :] = False
    cand[:, :margin] = False
    cand[:, w - margin :] = False
    c_in = cand[1:-1, 1:-1]
    m_c = L_sm[1:-1, 1:-1]
    is_max = (
        (m_c >= L_sm[:-2, :-2])
        & (m_c >= L_sm[:-2, 1:-1])
        & (m_c >= L_sm[:-2, 2:])
        & (m_c >= L_sm[1:-1, :-2])
        & (m_c >= L_sm[1:-1, 2:])
        & (m_c >= L_sm[2:, :-2])
        & (m_c >= L_sm[2:, 1:-1])
        & (m_c >= L_sm[2:, 2:])
    )
    cand[1:-1, 1:-1] = c_in & is_max
    ys_c, xs_c = np.where(cand)
    if ys_c.size == 0:
        return None

    levels = L_sm[ys_c, xs_c]
    plateau_count = np.zeros(len(levels), dtype=np.uint8)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            plateau_count += L_sm[ys_c + oy, xs_c + ox] >= 0.995 * levels
    candidates = np.flatnonzero(plateau_count < 4)
    order = candidates[np.argsort(levels[candidates])[::-1]]
    peaks = []
    for idx_o in order[:400]:
        y_i, x_i = int(ys_c[idx_o]), int(xs_c[idx_o])
        v_c = float(L_sm[y_i, x_i])
        win = L_sm[y_i - r_loc : y_i + r_loc + 1, x_i - r_loc : x_i + r_loc + 1]
        if v_c >= float(win.max()):
            peaks.append((v_c, y_i, x_i))
            if len(peaks) >= 40:
                break

    yy_p, xx_p = np.mgrid[0 : 2 * r + 1, 0 : 2 * r + 1].astype(np.float64) - r
    rr_p = np.hypot(xx_p, yy_p)
    ann_mask = (rr_p >= 0.70 * r) & (rr_p <= 0.98 * r)

    pt_hits = []
    for _, py, px in peaks[:40]:
        if py - r < 1 or py + r + 1 >= h or px - r < 1 or px + r + 1 >= w:
            continue
        patch = L[py - r : py + r + 1, px - r : px + r + 1]
        ann_vals = patch[ann_mask]
        ann_med = float(np.median(ann_vals))
        peak_val = float(patch[r, r])
        peak_h = peak_val - ann_med
        if peak_h < max(8.0 * sigma_bg, 1e-6):
            continue
        if int(np.sum(patch >= 0.995 * peak_val)) >= 4:
            continue
        if float(np.max(ann_vals) - ann_med) > 0.25 * peak_h:
            continue
        if float(np.percentile(ann_vals, 90) - ann_med) > 0.12 * peak_h:
            continue

        fit = _fit_2d_gaussian_lm(patch)
        if fit is None:
            continue
        if (
            fit["r2"] >= 0.92
            and abs(fit["x0"]) <= 1.5
            and abs(fit["y0"]) <= 1.5
            and fit["fwhm_min"] >= 0.9 * scale
            and fit["fwhm_maj"] <= 5.5 * scale
            and (fit["fwhm_maj"] / max(fit["fwhm_min"], 1e-9)) <= 1.65
            and fit["A"] >= 8.0 * sigma_bg
        ):
            pt_hits.append((fit["A"] / max(sigma_bg, 1e-9), py, px, fit))

    if not pt_hits:
        return None

    pt_hits.sort(reverse=True, key=lambda item: item[0])
    if len(pt_hits) == 1:
        _, py, px, f = pt_hits[0]
        x0, y0 = origin_xy
        detail = f"点源实测 (x={px + x0}, y={py + y0}, {f['fwhm_maj']:.2f}×{f['fwhm_min']:.2f} px, R²={f['r2']:.4f})"
        return float(f["fwhm"]), detail

    best_snr = pt_hits[0][0]
    top = [h_i for h_i in pt_hits if h_i[0] >= 0.35 * best_snr][:5]
    med = float(np.median([h_i[3]["fwhm"] for h_i in top]))
    detail = f"点源实测 ({len(top)} 颗星/卫星, 中值 {med:.2f} px)"
    return med, detail


def _bicubic_sample_2d(L: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Catmull-Rom 4x4 bicubic interpolation for smooth C1 edge-normal profiles."""
    h, w = L.shape
    iy = np.floor(sy).astype(np.int32)
    ix = np.floor(sx).astype(np.int32)
    ty = sy - iy
    tx = sx - ix

    def weights(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t2 = t * t
        t3 = t2 * t
        return (
            -0.5 * t + t2 - 0.5 * t3,
            1.0 - 2.5 * t2 + 1.5 * t3,
            0.5 * t + 2.0 * t2 - 1.5 * t3,
            -0.5 * t2 + 0.5 * t3,
        )

    wy = weights(ty)
    wx = weights(tx)
    out = np.zeros_like(sy, dtype=np.float64)
    for m in range(4):
        yy = np.clip(iy + m - 1, 0, h - 1)
        row = np.zeros_like(sy, dtype=np.float64)
        for n in range(4):
            row += wx[n] * L[yy, np.clip(ix + n - 1, 0, w - 1)]
        out += wy[m] * row
    return out


_SIGMA_TO_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _fit_edge_spread(s: np.ndarray, esf: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Fit a centered erf with free plateaus and check both half-height crossings of its sampled LSF."""
    centered = esf - esf.mean()
    variation = float(centered @ centered)
    if variation <= 1e-12:
        return None

    def error(sigma: float) -> float:
        model = np.fromiter(map(math.erf, s / (math.sqrt(2.0) * sigma)), dtype=np.float64, count=s.size)
        model -= model.mean()
        amplitude = float(centered @ model) / float(model @ model)
        if amplitude <= 0.0:
            return variation
        residual = centered - amplitude * model
        return float(residual @ residual)

    lo, hi = 0.25, float(s[-1]) / 2.0
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    err_left, err_right = error(left), error(right)
    for _ in range(24):
        if err_left <= err_right:
            hi, right, err_right = right, left, err_left
            left = hi - ratio * (hi - lo)
            err_left = error(left)
        else:
            lo, left, err_left = left, right, err_right
            right = lo + ratio * (hi - lo)
            err_right = error(right)
    sigma = (lo + hi) / 2.0
    r2 = 1.0 - error(sigma) / variation
    fitted_width = _SIGMA_TO_FWHM * sigma
    if r2 < 0.985:
        return None

    # Check the observed derivative on both sides. Only the validation derivative is lightly smoothed.
    lsf = np.convolve(np.gradient(esf, s), [0.25, 0.5, 0.25], mode="same")
    middle = np.flatnonzero(np.abs(s) <= max(0.75, sigma))
    peak = int(middle[np.argmax(lsf[middle])])
    half = 0.5 * float(lsf[peak])
    left_side = np.flatnonzero(lsf[:peak] <= half)
    right_side = np.flatnonzero(lsf[peak + 1:] <= half)
    if half <= 0 or left_side.size == 0 or right_side.size == 0:
        return None
    l = int(left_side[-1])
    r = int(peak + 1 + right_side[0])
    if l == 0 or r == len(s) - 1:
        return None
    xl = float(np.interp(half, lsf[l:l + 2], s[l:l + 2]))
    xr = float(np.interp(half, lsf[r - 1:r + 1][::-1], s[r - 1:r + 1][::-1]))
    lsf_width = xr - xl
    if not 0.65 * fitted_width <= lsf_width <= 1.45 * fitted_width:
        return None
    return fitted_width, lsf_width, r2


def _measure_edge_normal_fwhm(
    luminance: np.ndarray, scale: float, weight: Optional[np.ndarray] = None
) -> Optional[Tuple[float, str]]:
    """Align outer-limb normal cuts at half contrast and fit their median edge spread function."""
    h, w = luminance.shape
    half_len = min(max(8.0, 7.0 * scale), min(h, w) / 6.0)
    if half_len < 5:
        return None
    step = max(1, math.ceil(max(h, w) / 1024))
    if step == 1:
        coarse = np.asarray(luminance, dtype=np.float32)
    else:
        rows, cols = np.arange(0, h, step), np.arange(0, w, step)
        counts = np.diff(np.append(rows, h))[:, None] * np.diff(np.append(cols, w))[None, :]
        row_sums = np.add.reduceat(luminance, cols, axis=1, dtype=np.float32)
        coarse = np.add.reduceat(row_sums, rows, axis=0) / counts.astype(np.float32)

    if min(coarse.shape) < 3:
        return None
    sky, high = np.percentile(coarse, (10, 99.5))
    span = max(float(high - sky), 0.1 * float(coarse.max() - sky))
    if span <= 1e-9:
        return None
    background = border_connected(coarse <= sky + 0.15 * span)
    if not np.any(background):
        return None
    gy = coarse[2:, 1:-1] - coarse[:-2, 1:-1]
    gx = coarse[1:-1, 2:] - coarse[1:-1, :-2]
    strength = np.hypot(gy, gx)
    cy, cx = np.where(strength > 0.12 * strength.max())
    # Filter before ranking so high-contrast shadows cannot exhaust the candidate limit.
    direction_length = strength[cy, cx]
    reach = max(1.0, half_len / step)
    dark_y = np.clip(np.rint(cy + 1 - reach * gy[cy, cx] / direction_length).astype(int), 0, coarse.shape[0] - 1)
    dark_x = np.clip(np.rint(cx + 1 - reach * gx[cy, cx] / direction_length).astype(int), 0, coarse.shape[1] - 1)
    from_background = background[dark_y, dark_x]
    cy, cx = cy[from_background], cx[from_background]
    order = np.argsort(strength[cy, cx])[::-1]
    ds = 0.25
    grid = np.arange(-int(half_len / ds), int(half_len / ds) + 1) * ds
    search = max(2.0, 1.5 * step)
    radius = int(math.ceil((half_len + search + 3) / ds))
    probe = np.arange(-radius, radius + 1) * ds
    search_idx = np.flatnonzero(np.abs(probe) <= search)
    tail_count = max(5, len(grid) // 7)
    spacing = max(3.0 * scale, 2.0 * step)
    occupied = set()
    profiles = []
    for i in order[:2000]:
        ky, kx = int(cy[i]), int(cx[i])
        ey, ex = (ky + 1) * step + (step - 1) / 2, (kx + 1) * step + (step - 1) / 2
        cell = (int(ey / spacing), int(ex / spacing))
        if cell in occupied:
            continue
        g = float(strength[ky, kx])
        ny, nx = float(gy[ky, kx]) / g, float(gx[ky, kx]) / g
        py, px = ey + probe * ny, ex + probe * nx
        if py.min() < 1 or px.min() < 1 or py.max() >= h - 2 or px.max() >= w - 2:
            continue
        samples = _bicubic_sample_2d(luminance, py, px)
        gradient = np.convolve(np.gradient(samples), [0.25, 0.5, 0.25], mode="same")
        edge = float(probe[search_idx[np.argmax(gradient[search_idx])]])
        profile = np.interp(edge + grid, probe, samples)
        dark, light = float(np.median(profile[:tail_count])), float(np.median(profile[-tail_count:]))
        contrast = light - dark
        if contrast < 0.10 * span or dark > sky + 0.15 * span:
            continue
        if max(np.std(profile[:tail_count]), np.std(profile[-tail_count:])) > 0.12 * contrast:
            continue

        normalized = (profile - dark) / contrast
        crossings = np.flatnonzero((normalized[:-1] < 0.5) & (normalized[1:] >= 0.5))
        if crossings.size == 0:
            continue
        j = int(crossings[np.argmin(np.abs(grid[crossings]))])
        center = edge + float(np.interp(0.5, normalized[j:j + 2], grid[j:j + 2]))
        if abs(center - edge) > 2.0:
            continue
        sy, sx = ey + (center + grid) * ny, ex + (center + grid) * nx
        by, bx = (sy[:tail_count] / step).astype(int), (sx[:tail_count] / step).astype(int)
        if not np.any(background[by, bx]):
            continue
        if weight is not None:
            iy, ix = np.floor(sy).astype(np.intp), np.floor(sx).astype(np.intp)
            # A missing sample in the bicubic footprint would create or sharpen a false edge.
            if not all(np.all(weight[iy + dy, ix + dx] > 1e-12) for dy in (-1, 0, 1, 2) for dx in (-1, 0, 1, 2)):
                continue
        profiles.append((_bicubic_sample_2d(luminance, sy, sx) - dark) / contrast)
        occupied.add(cell)
        if len(profiles) >= 64:
            break

    if len(profiles) < 12:
        return None
    fit = _fit_edge_spread(grid, np.median(profiles, axis=0))
    if fit is None:
        return None
    fitted, measured, r2 = fit
    return fitted, f"外缘 ESF 拟合 ({len(profiles)} 条法线，双侧 LSF {measured:.2f} px，R²={r2:.4f})"


def _measure_empirical_fwhm(
    img_0to1: np.ndarray, is_color: bool, scale: float, kernel: str, param: float,
    weight_map: Optional[np.ndarray] = None, *, prefer_limb: bool = False,
) -> Tuple[float, str, str]:
    """Estimate the effective output PSF and distinguish measured widths from the sampling floor."""
    color = is_color and img_0to1.ndim == 3
    # Green has twice the Bayer sampling density and avoids blending residual color misregistration into the edge.
    luminance = img_0to1[:, :, 1] if color else img_0to1
    weight = weight_map[:, :, 1] if color and weight_map is not None and weight_map.ndim == 3 else weight_map
    sig_pix = scale / math.sqrt(12.0)
    sig_k = (param * scale) if kernel == "gaussian" else (param * scale / math.sqrt(12.0))
    floor = _SIGMA_TO_FWHM * math.hypot(sig_pix, sig_k)
    floor_detail = f"像元响应与投影核的高斯等效下限 {floor:.2f} px"

    def measure_point() -> Optional[Tuple[float, str]]:
        h, w = luminance.shape
        tile_width, tile_height = min(w, 1024), min(h, 1024)
        x0 = y0 = 0
        if h * w > 2_000_000:
            # Limit native-resolution point fitting to a tile. The separate ESF search uses the full field.
            step = max(2, min(h, w) // 256)
            view = luminance[::step, ::step]
            edge = np.hypot(view[2:, 1:-1] - view[:-2, 1:-1], view[1:-1, 2:] - view[1:-1, :-2])
            by, bx = np.unravel_index(int(np.argmax(edge)), edge.shape)
            y0 = max(0, min(h - tile_height, (by + 1) * step - tile_height // 2))
            x0 = max(0, min(w - tile_width, (bx + 1) * step - tile_width // 2))
            tile = img_0to1[y0:y0 + tile_height, x0:x0 + tile_width]
        else:
            tile = img_0to1
        point_plane = tile.mean(axis=-1, dtype=np.float64) if color else np.asarray(tile, dtype=np.float64)
        return _detect_point_source_fwhm(point_plane, scale, (x0, y0))

    methods = ("edge_esf", "point_source") if prefer_limb else ("point_source", "edge_esf")
    below_floor = None
    for method in methods:
        measured = _measure_edge_normal_fwhm(luminance, scale, weight) if method == "edge_esf" else measure_point()
        if measured is None:
            continue
        width, detail = measured
        if width < floor:
            below_floor = f"{floor_detail}，拟合值 {width:.2f} px 低于下限 · {detail}"
            continue
        return width, method, f"{detail} · {floor_detail}"
    return floor, "theoretical", below_floor or f"{floor_detail}，未取得有效的点源或外缘拟合"


def _splat_separable_2d(
    out_num: np.ndarray,
    out_den: np.ndarray,
    val_2d: np.ndarray,
    w_2d: np.ndarray,
    yc: np.ndarray,
    xc: np.ndarray,
    kernel: str,
    param: float,
    scale: float,
    fw: float,
) -> bool:
    """
    Sparse 1D separable Gaussian/Square Drizzle splatting into float32 (oh, ow) slices.
    Algebraically identical to `fw * (Oy.T @ (val_2d * w_2d) @ Ox)` without dense matrix allocation.
    Return whether the kernel footprint intersects the output on both axes.
    """
    oh, ow = out_num.shape
    if kernel == "gaussian":
        sig_out = scale * param
        lim = _GAUSSIAN_TRUNCATION * sig_out
        rad = int(math.ceil(lim + 0.5))
    elif kernel == "square":
        half_drop = 0.5 * scale * param
        rad = int(math.ceil(half_drop + 0.5))
    else:
        raise ValueError(f"Unsupported kernel: {kernel}")

    yc_arr = np.asarray(yc, dtype=np.float64)
    xc_arr = np.asarray(xc, dtype=np.float64)
    r_idx = np.where((yc_arr + rad + 0.5 >= 0.0) & (yc_arr - rad - 0.5 < float(oh)))[0]
    c_idx = np.where((xc_arr + rad + 0.5 >= 0.0) & (xc_arr - rad - 0.5 < float(ow)))[0]
    if r_idx.size == 0 or c_idx.size == 0:
        return False

    r0, r1 = int(r_idx[0]), int(r_idx[-1]) + 1
    c0, c1 = int(c_idx[0]), int(c_idx[-1]) + 1
    yc_s = yc_arr[r0:r1]
    xc_s = xc_arr[c0:c1]
    w_s = np.asarray(w_2d[r0:r1, c0:c1], dtype=np.float32)
    v_s = np.asarray(val_2d[r0:r1, c0:c1], dtype=np.float32) * w_s

    sh_s = r1 - r0
    sw_s = c1 - c0
    tmp_num = np.zeros((sh_s, ow), dtype=np.float32)
    tmp_den = np.zeros((sh_s, ow), dtype=np.float32)
    hits_x = hits_y = False

    is_reg = False
    if sw_s >= 2 and sh_s >= 2:
        step_xf = float(xc_s[1] - xc_s[0])
        step_yf = float(yc_s[1] - yc_s[0])
        step_x = int(round(step_xf))
        step_y = int(round(step_yf))
        if (
            step_x >= 1
            and step_y >= 1
            and abs(step_xf - step_x) < 1e-9
            and abs(step_yf - step_y) < 1e-9
            and np.allclose(np.diff(xc_s), step_xf, rtol=0.0, atol=1e-9)
            and np.allclose(np.diff(yc_s), step_yf, rtol=0.0, atol=1e-9)
        ):
            is_reg = True

    if is_reg:
        x0_f = float(xc_s[0])
        y0_f = float(yc_s[0])
        ix0_0 = int(math.floor(x0_f + 0.5))
        iy0_0 = int(math.floor(y0_f + 0.5))
        dx_base = float(ix0_0) - x0_f
        dy_base = float(iy0_0) - y0_f

        if kernel == "gaussian":
            inv_2sig2 = 0.5 / (sig_out * sig_out)
            for dx in range(-rad, rad + 1):
                d = dx_base + dx
                if abs(d) > lim:
                    continue
                wx = np.float32(math.exp(-d * d * inv_2sig2))
                t0 = ix0_0 + dx
                cs = max(0, (-t0 + step_x - 1) // step_x)
                ce = min(sw_s, (ow - 1 - t0) // step_x + 1)
                if ce <= cs:
                    continue
                tx0 = t0 + cs * step_x
                tx1 = t0 + (ce - 1) * step_x + 1
                hits_x = True
                tmp_num[:, tx0:tx1:step_x] += wx * v_s[:, cs:ce]
                tmp_den[:, tx0:tx1:step_x] += wx * w_s[:, cs:ce]

            for dy in range(-rad, rad + 1):
                d = dy_base + dy
                if abs(d) > lim:
                    continue
                wy = np.float32(math.exp(-d * d * inv_2sig2) * fw)
                t0 = iy0_0 + dy
                rs = max(0, (-t0 + step_y - 1) // step_y)
                re = min(sh_s, (oh - 1 - t0) // step_y + 1)
                if re <= rs:
                    continue
                ty0 = t0 + rs * step_y
                ty1 = t0 + (re - 1) * step_y + 1
                hits_y = True
                out_num[ty0:ty1:step_y, :] += wy * tmp_num[rs:re, :]
                out_den[ty0:ty1:step_y, :] += wy * tmp_den[rs:re, :]
        else:
            for dx in range(-rad, rad + 1):
                t0 = ix0_0 + dx
                t0_f = float(t0)
                wx_val = min(x0_f + half_drop, t0_f + 0.5) - max(x0_f - half_drop, t0_f - 0.5)
                if wx_val <= 0.0:
                    continue
                wx = np.float32(wx_val)
                cs = max(0, (-t0 + step_x - 1) // step_x)
                ce = min(sw_s, (ow - 1 - t0) // step_x + 1)
                if ce <= cs:
                    continue
                tx0 = t0 + cs * step_x
                tx1 = t0 + (ce - 1) * step_x + 1
                hits_x = True
                tmp_num[:, tx0:tx1:step_x] += wx * v_s[:, cs:ce]
                tmp_den[:, tx0:tx1:step_x] += wx * w_s[:, cs:ce]

            for dy in range(-rad, rad + 1):
                t0 = iy0_0 + dy
                t0_f = float(t0)
                wy_val = min(y0_f + half_drop, t0_f + 0.5) - max(y0_f - half_drop, t0_f - 0.5)
                if wy_val <= 0.0:
                    continue
                wy = np.float32(wy_val * fw)
                t0 = iy0_0 + dy
                rs = max(0, (-t0 + step_y - 1) // step_y)
                re = min(sh_s, (oh - 1 - t0) // step_y + 1)
                if re <= rs:
                    continue
                ty0 = t0 + rs * step_y
                ty1 = t0 + (re - 1) * step_y + 1
                hits_y = True
                out_num[ty0:ty1:step_y, :] += wy * tmp_num[rs:re, :]
                out_den[ty0:ty1:step_y, :] += wy * tmp_den[rs:re, :]
        return hits_x and hits_y

    ix0 = np.floor(xc_s + 0.5).astype(np.int32)
    iy0 = np.floor(yc_s + 0.5).astype(np.int32)
    unique_x = (ix0.size <= 1) or bool(np.all(np.diff(ix0) >= 1))
    unique_y = (iy0.size <= 1) or bool(np.all(np.diff(iy0) >= 1))

    if kernel == "gaussian":
        inv_2sig2 = 0.5 / (sig_out * sig_out)
        for dx in range(-rad, rad + 1):
            tx = ix0 + dx
            d_x = tx.astype(np.float64) - xc_s
            inb = (tx >= 0) & (tx < ow) & (np.abs(d_x) <= lim)
            if not np.any(inb):
                continue
            wx = np.exp(-(d_x[inb] ** 2) * inv_2sig2).astype(np.float32)
            tx_v = tx[inb]
            hits_x = True
            if unique_x:
                tmp_num[:, tx_v] += v_s[:, inb] * wx[None, :]
                tmp_den[:, tx_v] += w_s[:, inb] * wx[None, :]
            else:
                np.add.at(tmp_num, (slice(None), tx_v), v_s[:, inb] * wx[None, :])
                np.add.at(tmp_den, (slice(None), tx_v), w_s[:, inb] * wx[None, :])

        for dy in range(-rad, rad + 1):
            ty = iy0 + dy
            d_y = ty.astype(np.float64) - yc_s
            inb = (ty >= 0) & (ty < oh) & (np.abs(d_y) <= lim)
            if not np.any(inb):
                continue
            wy = (np.exp(-(d_y[inb] ** 2) * inv_2sig2) * fw).astype(np.float32)
            ty_v = ty[inb]
            hits_y = True
            if unique_y:
                out_num[ty_v, :] += tmp_num[inb, :] * wy[:, None]
                out_den[ty_v, :] += tmp_den[inb, :] * wy[:, None]
            else:
                np.add.at(out_num, ty_v, tmp_num[inb, :] * wy[:, None])
                np.add.at(out_den, ty_v, tmp_den[inb, :] * wy[:, None])
    else:
        for dx in range(-rad, rad + 1):
            tx = ix0 + dx
            tx_f = tx.astype(np.float64)
            wx_raw = np.minimum(xc_s + half_drop, tx_f + 0.5) - np.maximum(xc_s - half_drop, tx_f - 0.5)
            inb = (tx >= 0) & (tx < ow) & (wx_raw > 0.0)
            if not np.any(inb):
                continue
            wx = wx_raw[inb].astype(np.float32)
            tx_v = tx[inb]
            hits_x = True
            if unique_x:
                tmp_num[:, tx_v] += v_s[:, inb] * wx[None, :]
                tmp_den[:, tx_v] += w_s[:, inb] * wx[None, :]
            else:
                np.add.at(tmp_num, (slice(None), tx_v), v_s[:, inb] * wx[None, :])
                np.add.at(tmp_den, (slice(None), tx_v), w_s[:, inb] * wx[None, :])

        for dy in range(-rad, rad + 1):
            ty = iy0 + dy
            ty_f = ty.astype(np.float64)
            wy_raw = np.minimum(yc_s + half_drop, ty_f + 0.5) - np.maximum(yc_s - half_drop, ty_f - 0.5)
            inb = (ty >= 0) & (ty < oh) & (wy_raw > 0.0)
            if not np.any(inb):
                continue
            wy = (wy_raw[inb] * fw).astype(np.float32)
            ty_v = ty[inb]
            hits_y = True
            if unique_y:
                out_num[ty_v, :] += tmp_num[inb, :] * wy[:, None]
                out_den[ty_v, :] += tmp_den[inb, :] * wy[:, None]
            else:
                np.add.at(out_num, ty_v, tmp_num[inb, :] * wy[:, None])
                np.add.at(out_den, ty_v, tmp_den[inb, :] * wy[:, None])
    return hits_x and hits_y


def _rotated_square_overlap(
    dx: np.ndarray, dy: np.ndarray, cosine: float, sine: float, half_drop: float
) -> np.ndarray:
    """Area of a rotated drop intersecting unit pixels centered at (dx, dy) relative to the drop."""
    if min(abs(cosine), abs(sine)) <= 1e-14:
        wx = np.maximum(0.0, np.minimum(half_drop, dx + 0.5) - np.maximum(-half_drop, dx - 0.5))
        wy = np.maximum(0.0, np.minimum(half_drop, dy + 0.5) - np.maximum(-half_drop, dy - 0.5))
        return wx * wy

    abs_x, abs_y = np.abs(dx), np.abs(dy)
    abs_u = np.abs(cosine * dx + sine * dy)
    abs_v = np.abs(-sine * dx + cosine * dy)
    axis_sum = abs(cosine) + abs(sine)
    drop_extent = half_drop * axis_sum
    pixel_extent = 0.5 * axis_sum
    overlap = (
        (abs_x < drop_extent + 0.5) & (abs_y < drop_extent + 0.5)
        & (abs_u < half_drop + pixel_extent) & (abs_v < half_drop + pixel_extent)
    )
    pixel_inside = (abs_u + pixel_extent <= half_drop) & (abs_v + pixel_extent <= half_drop)
    drop_inside = (abs_x + drop_extent <= 0.5) & (abs_y + drop_extent <= 0.5)
    drop_area = (2.0 * half_drop) ** 2
    area = np.zeros(dx.shape, dtype=np.float64)
    area[pixel_inside] = 1.0
    area[drop_inside] = drop_area
    partial = overlap & ~pixel_inside & ~drop_inside
    if not np.any(partial):
        return area

    # Green's theorem: integrate the height clipped to the output pixel along each
    # of the drop's four oriented edges. On each edge the clipped height is piecewise linear.
    x_left = dx[partial] - 0.5
    x_right = x_left + 1.0
    y_bottom = dy[partial] - 0.5
    integral = np.zeros_like(x_left)
    x_start = half_drop * (sine - cosine)
    y_start = -half_drop * (sine + cosine)
    edge_x, edge_y = 2.0 * half_drop * cosine, 2.0 * half_drop * sine
    for ex, ey in ((edge_x, edge_y), (-edge_y, edge_x), (-edge_x, -edge_y), (edge_y, -edge_x)):
        if ex != 0.0:
            t_left = (x_left - x_start) / ex
            t_right = (x_right - x_start) / ex
            if ex < 0:
                t_left, t_right = t_right, t_left
            t0 = np.clip(t_left, 0.0, 1.0)
            t1 = np.clip(t_right, 0.0, 1.0)
            z0 = y_start + ey * t0 - y_bottom
            z1 = y_start + ey * t1 - y_bottom
            lower, upper = np.minimum(z0, z1), np.maximum(z0, z1)
            lo, hi = np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0)
            # Integral of the clipped ramp plus any plateau above its upper end.
            ramp = 0.5 * (hi + lo) * (hi - lo)
            plateau = np.maximum(upper - np.maximum(lower, 1.0), 0.0)
            dz = upper - lower
            mean_height = np.divide(ramp + plateau, dz, out=lo, where=dz > 0.0)
            integral -= ex * (t1 - t0) * mean_height
        x_start += ex
        y_start += ey
    area[partial] = np.clip(integral, 0.0, min(1.0, drop_area))
    return area


def _splat_rotated_2d(
    out_num: np.ndarray,
    out_den: np.ndarray,
    values: np.ndarray,
    weights: Optional[np.ndarray],
    y_source: np.ndarray,
    x_source: np.ndarray,
    cosine: float,
    sine: float,
    kernel: str,
    param: float,
    scale: float,
    fw: float,
    cancel_flag: Optional[Callable[[], bool]],
) -> bool:
    """Rotate source coordinates in output-pixel units and scatter only the local footprint."""
    if not values.size:
        return False
    oh, ow = out_num.shape
    sigma = scale * param
    if kernel == "gaussian":
        # The output-axis truncation matches the separable zero-rotation path.
        limit = _GAUSSIAN_TRUNCATION * sigma
        extent = limit
        inv_2sig2 = 0.5 / (sigma * sigma)
    elif kernel == "square":
        half_drop = 0.5 * scale * param
        extent = half_drop * (abs(cosine) + abs(sine)) + 0.5
    else:
        raise ValueError(f"Unsupported kernel: {kernel}")
    radius = math.ceil(extent)
    offsets = np.arange(-radius, radius + 1)
    num_flat, den_flat = out_num.reshape(-1), out_den.reshape(-1)
    pitch = min(np.diff(x_source).min(initial=np.inf), np.diff(y_source).min(initial=np.inf))
    # At wider spacing, two centers cannot round into the same unit pixel for a given tap.
    unique_targets = pitch > math.sqrt(2.0)

    def accumulate(flat: np.ndarray, numerator: np.ndarray, denominator: np.ndarray) -> None:
        if unique_targets:
            num_flat[flat] += numerator
            den_flat[flat] += denominator
        else:
            np.add.at(num_flat, flat, numerator)
            np.add.at(den_flat, flat, denominator)

    def gaussian_taps(centers: np.ndarray, rounded: np.ndarray, length: int) -> np.ndarray:
        target = rounded[None, :] + offsets[:, None]
        delta = target - centers[None, :]
        valid = (target >= 0) & (target < length) & (np.abs(delta) <= limit)
        return np.where(valid, np.exp(-delta * delta * inv_2sig2), 0.0)

    rows_per_tile = max(1, 65536 // x_source.size)
    used = False
    x = x_source[None, :]
    for first in range(0, y_source.size, rows_per_tile):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        last = min(first + rows_per_tile, y_source.size)
        y = y_source[first:last, None]
        xc = cosine * x - sine * y + ow / 2.0
        yc = sine * x + cosine * y + oh / 2.0
        visible = (xc >= -extent) & (xc <= ow - 1 + extent) & (yc >= -extent) & (yc <= oh - 1 + extent)
        if weights is not None:
            local_weights = weights[first:last]
            visible &= local_weights > 0
        if not np.any(visible):
            continue
        xc, yc = xc[visible], yc[visible]
        sample_weights = np.full(xc.shape, fw) if weights is None else fw * local_weights[visible]
        weighted_samples = values[first:last][visible] * sample_weights
        ix, iy = np.floor(xc + 0.5).astype(np.intp), np.floor(yc + 0.5).astype(np.intp)
        if kernel == "gaussian":
            wx = gaussian_taps(xc, ix, ow)
            wy = gaussian_taps(yc, iy, oh)
            flat_centers = iy * ow + ix
            for dy, wy_tap in zip(offsets, wy):
                if not np.any(wy_tap):
                    continue
                for dx, wx_tap in zip(offsets, wx):
                    footprint = wy_tap * wx_tap
                    support = footprint > 0.0
                    if not np.any(support):
                        continue
                    flat = flat_centers[support] + dy * ow + dx
                    tap = footprint[support]
                    accumulate(flat, tap * weighted_samples[support], tap * sample_weights[support])
                    used = True
            continue

        for dy in offsets:
            ty = iy + dy
            valid_y = (ty >= 0) & (ty < oh) & (np.abs(ty - yc) <= extent)
            if not np.any(valid_y):
                continue
            for dx in offsets:
                tx = ix + dx
                valid = valid_y & (tx >= 0) & (tx < ow) & (np.abs(tx - xc) <= extent)
                if not np.any(valid):
                    continue
                valid_idx = np.flatnonzero(valid)
                ddx, ddy = tx[valid_idx] - xc[valid_idx], ty[valid_idx] - yc[valid_idx]
                footprint = _rotated_square_overlap(ddx, ddy, cosine, sine, half_drop)
                positive = footprint > 0.0
                if not np.any(positive):
                    continue
                valid_idx = valid_idx[positive]
                tap = footprint[positive]
                flat = ty[valid_idx] * ow + tx[valid_idx]
                accumulate(flat, tap * weighted_samples[valid_idx], tap * sample_weights[valid_idx])
                used = True
    return used


def _run_lunar_multi_ap_drizzle(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    plan: LunarSamplingPlan,
    is_color: bool,
    bayer_pattern: str,
    scale: float,
    out_h: int,
    out_w: int,
    kernel: str,
    param: float,
    use_flux_norm: bool,
    keep_frac: Optional[float],
    report: Callable[[int, str], None],
    cancel_flag: Optional[Callable[[], bool]],
) -> DrizzleResult:
    """Multi-AP Hann-blended Drizzle for lunar and solar surfaces."""
    rgb_input = dataset.rgb_crops is not None
    color_output = is_color or rgb_input
    n_ch = 3 if color_output else 1
    ch, cw = dataset.crop_h, dataset.crop_w
    out_cy, out_cx = out_h / 2.0, out_w / 2.0

    eff_keep_frac = 1.0 if keep_frac is None else float(np.clip(keep_frac, 0.01, 1.0))
    channel_steps = np.broadcast_to(scale / plan.channel_scales, (n_ch,))
    crop_offsets = np.broadcast_to(plan.channel_offsets_xy, (n_ch, len(dataset.crops), 2))
    shifts_out = crop_offsets * channel_steps[:, None, None]
    step_delta = scale - channel_steps
    has_rotation = plan.has_rotation

    ap_sz = plan.ap_size
    half = ap_sz // 2
    M = len(plan.aps)

    # 2D sin^2 Hann blending weight so 50%-overlapping APs sum cleanly without seams
    h1d = np.sin(math.pi * (np.arange(ap_sz, dtype=np.float64) + 0.5) / ap_sz) ** 2
    W_ap = np.maximum(0.02, np.outer(h1d, h1d)).astype(np.float32)

    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        r_sy, r_sx = slices["R"]
        g1_sy, g1_sx = slices["G1"]
        g2_sy, g2_sx = slices["G2"]
        b_sy, b_sx = slices["B"]
        ch_slices = (
            [(r_sy, r_sx, np.ascontiguousarray(W_ap[r_sy::2, r_sx::2]))],
            [
                (g1_sy, g1_sx, np.ascontiguousarray(W_ap[g1_sy::2, g1_sx::2])),
                (g2_sy, g2_sx, np.ascontiguousarray(W_ap[g2_sy::2, g2_sx::2])),
            ],
            [(b_sy, b_sx, np.ascontiguousarray(W_ap[b_sy::2, b_sx::2]))],
        )
    else:
        ch_slices = (((0, 0, W_ap),),) * n_ch

    ap_offs = np.arange(ap_sz, dtype=np.float64)
    stride = 2 if is_color else 1

    num = np.zeros((n_ch, out_h, out_w), dtype=np.float32)
    den = np.zeros((n_ch, out_h, out_w), dtype=np.float32)
    used_frame_set: set[int] = set()

    # Bound the correction throughout the crop so the separable path keeps the full local footprint.
    far_edge_shifts = shifts_out + step_delta[:, None, None] * np.array([cw, ch])
    max_shift = max(float(np.max(np.abs(shifts_out))), float(np.max(np.abs(far_edge_shifts))))
    max_drop = float(channel_steps.max()) * max(param, 1.0)
    pad_out = int(math.ceil((half + 5.0) * scale + max_shift + _GAUSSIAN_TRUNCATION * max_drop + 4.0))

    criteria = "局部锐度与 R/B 相位" if is_color else "局部锐度"
    report(8, f"月面多点 AP Drizzle ({M} 个 AP, {criteria}选帧，局部保留 {int(round(eff_keep_frac * 100))}%)...")
    rep_step_m = max(1, M // 30)

    for m, ap in enumerate(plan.aps):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        top_cand = ap.indices
        if not top_cand.size:
            continue

        ax, ay = ap.offset_xy

        fs_arr = align_res.alphas[top_cand] if use_flux_norm else np.ones(len(top_cand), dtype=np.float64)
        fs_arr = np.maximum(fs_arr, 1e-3)

        if not has_rotation:
            out_ap_x = ax * scale + out_cx
            out_ap_y = ay * scale + out_cy
            ox0 = max(0, int(math.floor(out_ap_x)) - pad_out)
            ox1 = min(out_w, int(math.ceil(out_ap_x)) + pad_out + 1)
            oy0 = max(0, int(math.floor(out_ap_y)) - pad_out)
            oy1 = min(out_h, int(math.ceil(out_ap_y)) + pad_out + 1)
            if ox1 <= ox0 or oy1 <= oy0:
                continue

        for j, k in enumerate(top_cand):
            fw = float(ap.weights[j])
            fs = float(fs_arr[j])
            kx_k, ky_k = ap.centers_xy[j]
            # Keep the reference window at its mapped origin and clip only its observed part.
            # The even origin and the matching Hann slice preserve the Bayer phase at the sensor edge.
            px0, py0 = ap.origins_xy[j]
            x0, x1 = max(0, px0), min(cw, px0 + ap_sz)
            y0, y1 = max(0, py0), min(ch, py0 + ap_sz)
            if x1 <= x0 or y1 <= y0:
                continue
            lx0, lx1 = x0 - px0, x1 - px0
            ly0, ly1 = y0 - py0, y1 - py0
            frame_used = False
            x_raw = px0 + ap_offs[lx0:lx1]
            y_raw = py0 + ap_offs[ly0:ly1]
            x_in = (ax + (x_raw - kx_k)) * scale
            y_in = (ay + (y_raw - ky_k)) * scale
            source = (dataset.rgb_crops[k, :, y0:y1, x0:x1] if rgb_input
                      else dataset.crops[k, y0:y1, x0:x1])
            if has_rotation:
                patch_ap = source.astype(np.float64) / fs
                theta = math.radians(float(plan.angles_deg[k]))
                ct, st = math.cos(theta), math.sin(theta)
            else:
                patch_ap = source.astype(np.float32) * np.float32(1.0 / fs)

            for c in range(n_ch):
                dx_c, dy_c = shifts_out[c, k]
                # Invert the channel transform in the original crop coordinates,
                # before the common alignment and field rotation are projected.
                xc = x_in - (dx_c + step_delta[c] * x_raw)
                yc = y_in - (dy_c + step_delta[c] * y_raw)
                plane = patch_ap[c] if rgb_input else patch_ap
                if has_rotation:
                    num_c, den_c = num[c], den[c]
                else:
                    yc += out_cy - oy0
                    xc += out_cx - ox0
                    num_c, den_c = num[c, oy0:oy1, ox0:ox1], den[c, oy0:oy1, ox0:ox1]
                for sy_c, sx_c, w_sub in ch_slices[c]:
                    y_win = slice(ly0 // stride, (ly1 + stride - 1 - sy_c) // stride)
                    x_win = slice(lx0 // stride, (lx1 + stride - 1 - sx_c) // stride)
                    values = plane[sy_c::stride, sx_c::stride]
                    weights = w_sub[y_win, x_win]
                    if has_rotation:
                        frame_used |= _splat_rotated_2d(
                            num_c, den_c, values, weights, yc[sy_c::stride], xc[sx_c::stride],
                            ct, st, kernel, param, channel_steps[c], fw, cancel_flag,
                        )
                    else:
                        frame_used |= _splat_separable_2d(
                            num_c, den_c, values, weights, yc[sy_c::stride], xc[sx_c::stride],
                            kernel, param, channel_steps[c], fw,
                        )

            if frame_used:
                used_frame_set.add(int(k))

        if (m + 1) % rep_step_m == 0 or (m + 1) == M:
            report(12 + int(80 * (m + 1) / M), f"月面 AP 重建进度 {m + 1} / {M} 区块...")

    nz = den > 1e-12
    if not np.any(nz):
        raise ValueError("月面 Drizzle 没有有效覆盖，请检查帧选择、配准和输出画幅")
    num[nz] /= den[nz]
    num[~nz] = 0.0
    num /= np.float32(max(dataset.raw_max, 1e-6))

    my = max(4, out_h // 8)
    mx = max(4, out_w // 8)
    c_den = den[:, my : out_h - my, mx : out_w - mx]
    ch_names = ("R", "G", "B") if color_output else ("Mono",)
    stats: Dict[str, dict] = {}
    for c, cname in enumerate(ch_names):
        w_c = c_den[c]
        stats[cname] = {
            "min": float(w_c.min()),
            "mean": float(w_c.mean()),
            "cv": float(w_c.std() / max(float(w_c.mean()), 1e-9)),
            "zeros": int(np.sum(w_c <= 1e-12)),
        }

    img_out = np.ascontiguousarray(num[0]) if not color_output else np.ascontiguousarray(np.transpose(num, (1, 2, 0)))
    den_out = np.ascontiguousarray(den[0]) if not color_output else np.ascontiguousarray(np.transpose(den, (1, 2, 0)))
    est_fwhm, est_method, est_detail = _measure_empirical_fwhm(
        img_out, color_output, scale, kernel, param, den_out, prefer_limb=True
    )
    n_used = len(used_frame_set)
    report(100, f"月面多点 AP Drizzle 完成 ({M} 区块)，{est_detail}")
    return DrizzleResult(
        image_0to1=img_out,
        weight_map=den_out,
        weight_stats=stats,
        est_fwhm_px=est_fwhm,
        used_frames=int(n_used),
        scale=float(scale),
        out_size=int(max(out_h, out_w)),
        kernel=kernel,
        param=float(param),
        is_color=color_output,
        est_fwhm_method=est_method,
        est_fwhm_detail=est_detail,
        out_h=int(out_h),
        out_w=int(out_w),
        keep_pct=int(round(eff_keep_frac * 100)),
    )


def _smooth_transit_chroma(image: np.ndarray, weights: np.ndarray, scale: float) -> None:
    """Estimate local Bayer color ratios while preserving the sampled green structure."""
    green = image[1]
    peak = float(green.max())
    if not math.isfinite(peak) or peak <= 1e-8:
        return

    sky_threshold = 0.025 * peak
    signal = green > sky_threshold
    rows = np.flatnonzero(signal.any(axis=1))
    cols = np.flatnonzero(signal.any(axis=0))
    # A Gaussian FWHM of one red/blue CFA sample spacing suppresses short-range color mottling.
    sigma = 2.0 * scale / 2.35482
    halo = int(math.ceil(3.0 * sigma))
    ys = slice(max(0, rows[0] - halo), min(green.shape[0], rows[-1] + halo + 1))
    xs = slice(max(0, cols[0] - halo), min(green.shape[1], cols[-1] + halo + 1))
    crop = image[:, ys, xs]
    covered = np.all(weights[:, ys, xs] > 1e-12, axis=0)
    samples = np.moveaxis(np.where(covered, crop, 0.0), 0, -1)
    smoothed = _gaussian_blur_3d(samples, sigma)
    guide = smoothed[..., 1]
    strength = np.clip((guide - sky_threshold) / (0.08 * peak), 0.0, 1.0) * covered
    for channel in (0, 2):
        ratio = smoothed[..., channel] / np.maximum(guide, sky_threshold)
        crop[channel] += strength * (crop[1] * ratio - crop[channel])


def _blend_transit_detail(
    image: np.ndarray, numerator: np.ndarray, weights: np.ndarray, scale: float, raw_max: float,
) -> bool:
    """Fuse measured detail from the sharp frames into the luminance of the full stack."""
    base = image[1 if len(image) == 3 else 0].astype(np.float64)
    h, w = base.shape
    if min(h, w) < 2:
        return False
    decay = -2 * np.pi**2 * scale**2 * (np.fft.fftfreq(h)[:, None]**2 + np.fft.rfftfreq(w)[None, :]**2)

    def filtered(data: np.ndarray, transfer: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.fft.rfft2(data) * transfer, s=(h, w), axes=(-2, -1))

    def observed(signal: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean_weight = float(weight.mean())
        relative = weight / max(mean_weight, 1e-12)
        valid = relative > 0.12
        plane = np.divide(signal, weight, out=raw_max * base.copy(), where=valid) / raw_max
        return plane, np.clip((relative - 0.12) / 0.50, 0.0, 1.0)

    anchor, anchor_weight = observed(numerator[0], weights[0])
    support, support_weight = observed(numerator[1], weights[1])
    lucky, lucky_weight = observed(numerator.sum(axis=0), weights.sum(axis=0))
    coverage = anchor_weight * support_weight * lucky_weight
    if not np.any(coverage):
        return False

    luminance = filtered(base, np.exp(0.95**2 * decay))
    peak = float(luminance.max())
    if peak <= 1e-8:
        return False

    # Measure the edges on the full stack, where shot noise is already averaged down.
    gy, gx = np.gradient(luminance, 1.0 / scale)
    gradient_power = (gx**2 + gy**2) / np.maximum(luminance, 0.095 * peak)**2
    edge_strength = np.sqrt(np.maximum(filtered(gradient_power, np.exp(0.55**2 * decay)), 0.0))
    edge = np.clip((edge_strength - 0.055) / 0.07, 0.0, 1.0)
    if not np.any(edge * coverage):
        return False

    # The upper frequencies come from the full stack. In the recoverable band, use disagreement
    # between separate exposures as a local estimate of noise and residual motion.
    band = np.exp(0.82**2 * decay) - np.exp(3.0**2 * decay)
    base_detail = filtered(base, band)
    lucky_detail = filtered(lucky, band)
    anchor_detail = filtered(anchor, band)
    support_detail = filtered(support, band)
    window = np.exp(1.5**2 * decay)
    shared = np.maximum(filtered(anchor_detail * support_detail, window), 0.0)
    disagreement = np.maximum(filtered((anchor_detail - support_detail)**2, window), 0.0)
    trust = shared / np.maximum(shared + 0.70 * disagreement, 1e-12)
    correction = trust * (lucky_detail - base_detail + trust * (anchor_detail - lucky_detail))

    foreground = np.clip((luminance / peak - 0.025) / 0.085, 0.0, 1.0)
    yy, xx = np.ogrid[:h, :w]
    edge_distance = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    aperture = np.clip(edge_distance / max(4 * scale, 1.0), 0.0, 1.0)
    delta = correction * coverage * foreground * edge * aperture
    if not np.any(np.abs(delta) > 1e-8 * peak):
        return False
    # Apply the luminance correction equally to the channel ratios of the full stack.
    image *= np.maximum(0.0, 1.0 + delta / np.maximum(base, 0.02 * peak))[None, :, :]
    return True


def run_drizzle(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    selected_indices: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    scale: float = 2.0,
    out_size: int = 256,
    kernel: str = "gaussian",
    param: float = 0.35,
    use_flux_norm: bool = True,
    use_quality_weights: bool = False,
    use_rgb_align: bool = True,
    derot_rate_deg_per_min: float = 0.0,
    epoch_offset_deg: float = 0.0,
    out_hw: Optional[Tuple[int, int]] = None,
    keep_frac: Optional[float] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    *,
    lunar_plan: Optional[LunarSamplingPlan] = None,
    preserve_transit_detail: bool = False,
    smooth_transit_chroma: bool = False,
) -> DrizzleResult:
    """
    Execute exact single-pass Bayer or Mono Drizzle reconstruction (supporting rectangular frames & Lunar Multi-AP).

    Coordinate convention:
      All crops and outputs are TOP-DOWN.
      Input pixel (y_loc, x_loc) relative to frame center (cy_l, cx_l):
        1. Invert sensor-fixed RGB shifts and, for lunar Bayer, relative magnification
        2. Apply per-frame Alt-Az derotation + epoch rotation angle theta_k
        3. Scale by `scale` onto output pixel coordinates centered at (out_w/2, out_h/2)

    Lunar calls may supply the same sampling plan used for kernel estimation.
    Without a plan, the eligible frames and keep fraction determine the local selection.
    """
    rgb_input = dataset.rgb_crops is not None
    is_color = is_color and not rgb_input
    color_output = is_color or rgb_input
    idx_arr = np.asarray(selected_indices, dtype=np.int32)
    if idx_arr.size == 0:
        raise ValueError("未选中任何帧进行 Drizzle 重建")

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    if out_hw is not None:
        out_h, out_w = int(out_hw[0]), int(out_hw[1])
    else:
        out_h, out_w = int(out_size), int(out_size)

    if align_res.lunar_ap is not None:
        if lunar_plan is None:
            lunar_plan = build_lunar_sampling_plan(
                dataset, align_res, idx_arr, is_color, bayer_pattern, scale, keep_frac,
                use_quality_weights=use_quality_weights, use_rgb_align=use_rgb_align,
                derot_rate_deg_per_min=derot_rate_deg_per_min, epoch_offset_deg=epoch_offset_deg,
                cancel_flag=cancel_flag,
            )
        elif lunar_plan.key != lunar_sampling_key(
            dataset, align_res, idx_arr, is_color, bayer_pattern, scale, keep_frac,
            use_quality_weights=use_quality_weights, use_rgb_align=use_rgb_align,
            derot_rate_deg_per_min=derot_rate_deg_per_min, epoch_offset_deg=epoch_offset_deg,
        ):
            raise ValueError("月面选帧方案已失效，请按当前帧和设置重新生成")
        return _run_lunar_multi_ap_drizzle(
            dataset,
            align_res,
            lunar_plan,
            is_color,
            bayer_pattern,
            scale=scale,
            out_h=out_h,
            out_w=out_w,
            kernel=kernel,
            param=param,
            use_flux_norm=use_flux_norm,
            keep_frac=keep_frac,
            report=report,
            cancel_flag=cancel_flag,
        )

    n_ch = 3 if color_output else 1
    ch = dataset.crop_h
    cw = dataset.crop_w
    out_cy = out_h / 2.0
    out_cx = out_w / 2.0

    # Per-frame weights
    if use_quality_weights:
        q_norm = _quality_frame_weights(align_res.quality_score[idx_arr])
    else:
        q_norm = np.ones(len(idx_arr), dtype=np.float64)

    flux_scales = align_res.alphas[idx_arr] if use_flux_norm else np.ones(len(idx_arr), dtype=np.float64)
    flux_scales = np.maximum(flux_scales, 1e-3)

    # RGB atmospheric dispersion offsets (measured at 2x, scale proportionally to current `scale`)
    if is_color and use_rgb_align:
        disp_scale = scale / 2.0
        rgb_shifts = {
            0: (align_res.rgb_offsets_2x[0][0] * disp_scale, align_res.rgb_offsets_2x[0][1] * disp_scale),
            1: (0.0, 0.0),
            2: (align_res.rgb_offsets_2x[2][0] * disp_scale, align_res.rgb_offsets_2x[2][1] * disp_scale),
        }
    else:
        rgb_shifts = {c: (0.0, 0.0) for c in range(n_ch)}

    # Per-frame rotation angles:
    # `derot_rate_deg_per_min` is the forward sky rotation rate in TOP-DOWN coordinates,
    # so we apply `-rate_per_sec * (t - t_mid)` to cancel the field rotation.
    inc_ts = dataset.timestamps_sec[dataset.included]
    t_mid = 0.5 * (float(inc_ts.min()) + float(inc_ts.max())) if inc_ts.size > 0 else 0.0
    rate_per_sec = derot_rate_deg_per_min / 60.0
    thetas_deg = -rate_per_sec * (dataset.timestamps_sec[idx_arr] - t_mid) + epoch_offset_deg
    has_rotation = bool(np.any(np.abs(thetas_deg) > 1e-4))

    input_type = "RGB" if rgb_input else "Bayer" if is_color else "Mono"
    report(5, f"开始 {input_type} {scale:.1f}× Drizzle ({len(idx_arr)} 帧, {out_w}×{out_h}, {kernel}, param={param:.2f})...")

    num = np.zeros((n_ch, out_h, out_w), dtype=np.float32)
    den = np.zeros((n_ch, out_h, out_w), dtype=np.float32)
    detail_layers: dict[int, int] = {}
    detail_num = detail_den = None
    detail_pad_y = max(0, (out_h - int(round(scale * min(ch, 224)))) // 2)
    detail_pad_x = max(0, (out_w - int(round(scale * min(cw, 224)))) // 2)
    if preserve_transit_detail and dataset.mode == "transit":
        candidates = np.unique(idx_arr)
        if candidates.size >= 3:
            order = np.argsort(-align_res.quality_score[candidates], kind="stable")
            detail_layers = {int(k): min(i, 1) for i, k in enumerate(candidates[order[:6]])}
            detail_shape = (2, out_h - 2 * detail_pad_y, out_w - 2 * detail_pad_x)
            detail_num = np.zeros(detail_shape, dtype=np.float32)
            detail_den = np.zeros(detail_shape, dtype=np.float32)
    detail_channel = 1 if color_output else 0
    projected_detail: set[int] = set()
    ys_loc = np.arange(ch, dtype=np.float64)
    xs_loc = np.arange(cw, dtype=np.float64)
    stride = 2 if is_color else 1
    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        ch_slices = ((slices["R"],), (slices["G1"], slices["G2"]), (slices["B"],))
    else:
        ch_slices = (((0, 0),),) * n_ch

    progress_text = "消场旋 Drizzle 投影" if has_rotation else "Drizzle 投影进度"
    step_rep = max(1, len(idx_arr) // 20)
    for j, k in enumerate(idx_arr):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        fw = float(q_norm[j])
        cx_l, cy_l = align_res.shifts_xy[k] - dataset.origins[k]
        if rgb_input:
            patch = dataset.rgb_crops[k].astype(np.float64)
            if dataset.rgb_bg_vals is not None:
                patch -= dataset.rgb_bg_vals[k, :, None, None]
        else:
            patch = subtract_bg_crop(dataset.crops[k], dataset.bg_vals[k], is_color, bayer_pattern)
        if has_rotation:
            patch /= float(flux_scales[j])
            theta = math.radians(float(thetas_deg[j]))
            ct, st = math.cos(theta), math.sin(theta)
        else:
            patch = (patch * np.float32(1.0 / float(flux_scales[j]))).astype(np.float32)
        sm = dataset.static_masks[k] if dataset.static_masks is not None else None
        detail_layer = detail_layers.get(int(k))

        for c in range(n_ch):
            dx_c, dy_c = rgb_shifts[c]
            plane = patch[c] if rgb_input else patch
            if has_rotation:
                yc = (ys_loc - cy_l) * scale - dy_c
                xc = (xs_loc - cx_l) * scale - dx_c
            else:
                yc = (ys_loc - cy_l) * scale + out_cy - dy_c
                xc = (xs_loc - cx_l) * scale + out_cx - dx_c
            for sy_c, sx_c in ch_slices[c]:
                values = plane[sy_c::stride, sx_c::stride]
                weights = sm[sy_c::stride, sx_c::stride] if sm is not None else None
                if has_rotation:
                    _splat_rotated_2d(
                        num[c], den[c], values, weights, yc[sy_c::stride], xc[sx_c::stride],
                        ct, st, kernel, param, scale, fw, cancel_flag,
                    )
                else:
                    _splat_separable_2d(
                        num[c], den[c], values, weights if weights is not None else np.ones_like(values),
                        yc[sy_c::stride], xc[sx_c::stride], kernel, param, scale, fw,
                    )
                if detail_layer is not None and c == detail_channel:
                    assert detail_num is not None and detail_den is not None
                    dy, dx = yc[sy_c::stride], xc[sx_c::stride]
                    if has_rotation:
                        used = _splat_rotated_2d(
                            detail_num[detail_layer], detail_den[detail_layer], values, weights, dy, dx,
                            ct, st, "gaussian", 0.40, scale, 1.0, cancel_flag,
                        )
                    else:
                        used = _splat_separable_2d(
                            detail_num[detail_layer], detail_den[detail_layer],
                            values, weights if weights is not None else np.ones_like(values),
                            dy - detail_pad_y, dx - detail_pad_x, "gaussian", 0.40, scale, 1.0,
                        )
                    if used:
                        projected_detail.add(int(k))

        if (j + 1) % step_rep == 0 or j + 1 == len(idx_arr):
            report(10 + int(82 * (j + 1) / len(idx_arr)), f"{progress_text} {j + 1} / {len(idx_arr)} 帧...")

    nz = den > 1e-12
    num[nz] /= den[nz]
    num[~nz] = 0.0
    num /= np.float32(max(dataset.raw_max, 1e-6))
    if smooth_transit_chroma and dataset.mode == "transit" and is_color and use_rgb_align:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        report(93, "正在修正空间站 Bayer 重建的局部色块…")
        _smooth_transit_chroma(num, den, scale)
    detail_frames = 0
    if detail_num is not None and detail_den is not None and len(projected_detail) >= 3:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        report(94, "正在融合清晰帧的亮度细节…")
        roi = num[:, detail_pad_y:out_h - detail_pad_y, detail_pad_x:out_w - detail_pad_x]
        if _blend_transit_detail(roi, detail_num, detail_den, scale, max(dataset.raw_max, 1e-6)):
            detail_frames = len(projected_detail)

    # Weight statistics in central 75% region (avoiding outermost shift boundary)
    my = max(4, out_h // 8)
    mx = max(4, out_w // 8)
    c_den = den[:, my : out_h - my, mx : out_w - mx]
    ch_names = ("R", "G", "B") if color_output else ("Mono",)
    stats: Dict[str, dict] = {}
    for c, cname in enumerate(ch_names):
        w_c = c_den[c]
        stats[cname] = {
            "min": float(w_c.min()),
            "mean": float(w_c.mean()),
            "cv": float(w_c.std() / max(float(w_c.mean()), 1e-9)),
            "zeros": int(np.sum(w_c <= 1e-12)),
        }

    if not color_output:
        img_out = np.ascontiguousarray(num[0])
        den_out = np.ascontiguousarray(den[0])
    else:
        img_out = np.ascontiguousarray(np.transpose(num, (1, 2, 0)))
        den_out = np.ascontiguousarray(np.transpose(den, (1, 2, 0)))

    if keep_frac is not None:
        keep_pct = int(round(float(np.clip(keep_frac, 0.01, 1.0)) * 100))
    else:
        n_inc = max(1, int(np.count_nonzero(dataset.included)))
        keep_pct = int(round(100.0 * min(len(idx_arr), n_inc) / n_inc))

    est_fwhm, est_method, est_detail = _measure_empirical_fwhm(img_out, color_output, scale, kernel, param, den_out)
    report(100, f"Drizzle 完成！有效叠加 {len(idx_arr)} 帧，{est_detail}")
    return DrizzleResult(
        image_0to1=img_out,
        weight_map=den_out,
        weight_stats=stats,
        est_fwhm_px=est_fwhm,
        used_frames=int(len(idx_arr)),
        scale=float(scale),
        out_size=int(max(out_h, out_w)),
        kernel=kernel,
        param=float(param),
        is_color=color_output,
        est_fwhm_method=est_method,
        est_fwhm_detail=est_detail,
        out_h=int(out_h),
        out_w=int(out_w),
        transit_detail_frames=detail_frames,
        keep_pct=keep_pct,
    )
