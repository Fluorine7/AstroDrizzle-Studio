"""Unified 2D Bayer / Mono Drizzle engine supporting Square & Gaussian kernels, RGB dispersion, and Alt-Az derotation."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .extractor import ExtractedDataset
from .io_formats import bayer_masks
from .registration import AlignmentResult, subtract_bg_batch, subtract_bg_crop

warnings.filterwarnings("ignore", category=RuntimeWarning)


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
    est_fwhm_method: str = "edge_normal"
    est_fwhm_detail: str = ""
    out_h: int = 0
    out_w: int = 0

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


def recommend_drizzle_params(
    shifts_xy: np.ndarray,
    selected_indices: np.ndarray,
    is_color: bool,
    scale: float = 2.0,
    preferred_kernel: Optional[str] = None,
) -> KernelRecommendation:
    """
    Simulate periodic unit-cell subpixel phase coverage across the selected frames' actual
    shifts (period P=2.0 raw px for Bayer R/B sub-grid, P=1.0 for Mono) and recommend the
    tightest kernel parameter that avoids holes and keeps weight-map CV well-behaved.
    """
    idx_arr = np.asarray(selected_indices, dtype=np.int32)
    if idx_arr.size == 0:
        k_def = preferred_kernel or "gaussian"
        p_def = 0.45 if k_def == "gaussian" else 0.90
        return KernelRecommendation(k_def, p_def, 0.0, 1.0, "无有效帧，使用默认参数")

    if idx_arr.size > 600:
        sub_idx = idx_arr[np.linspace(0, idx_arr.size - 1, 600, dtype=int)]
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
    vv, uu = np.meshgrid(v, u, indexing="ij")  # (M, M)

    def eval_gaussian(sigma: float) -> Tuple[float, float]:
        r_lim2 = (2.5 * sigma) ** 2
        inv_2s2 = 0.5 / (sigma * sigma)
        wrap_r = int(math.ceil((2.5 * sigma + 0.5 * period) / period))
        dx0 = ((uu[:, :, None] - px[None, None, :] + 0.5 * period) % period) - 0.5 * period
        dy0 = ((vv[:, :, None] - py[None, None, :] + 0.5 * period) % period) - 0.5 * period
        w_acc = np.zeros((m_grid, m_grid), dtype=np.float64)
        for my in range(-wrap_r, wrap_r + 1):
            dy_m = dy0 + my * period
            for mx in range(-wrap_r, wrap_r + 1):
                dx_m = dx0 + mx * period
                r2 = dx_m * dx_m + dy_m * dy_m
                w_acc += np.sum(np.where(r2 <= r_lim2, np.exp(-r2 * inv_2s2), 0.0), axis=2)
        mean_w = float(w_acc.mean())
        if mean_w <= 1e-12:
            return 9.99, 0.0
        return float(w_acc.std() / mean_w), float(w_acc.min() / mean_w)

    def eval_square(pixfrac: float) -> Tuple[float, float]:
        half_drop = 0.5 * pixfrac
        half_out = 0.5 / max(scale, 0.5)
        wrap_r = int(math.ceil((half_drop + half_out + 0.5 * period) / period))
        dx0 = ((u[:, None] - px[None, :] + 0.5 * period) % period) - 0.5 * period
        dy0 = ((v[:, None] - py[None, :] + 0.5 * period) % period) - 0.5 * period
        ox = np.zeros((m_grid, len(px)), dtype=np.float64)
        oy = np.zeros((m_grid, len(py)), dtype=np.float64)
        for m in range(-wrap_r, wrap_r + 1):
            dx_m = dx0 + m * period
            dy_m = dy0 + m * period
            ox += np.maximum(0.0, np.minimum(half_drop, dx_m + half_out) - np.maximum(-half_drop, dx_m - half_out))
            oy += np.maximum(0.0, np.minimum(half_drop, dy_m + half_out) - np.maximum(-half_drop, dy_m - half_out))
        w_acc = oy @ ox.T
        mean_w = float(w_acc.mean())
        if mean_w <= 1e-12:
            return 9.99, 0.0
        return float(w_acc.std() / mean_w), float(w_acc.min() / mean_w)

    kernel = preferred_kernel if preferred_kernel in ("gaussian", "square") else "gaussian"
    n_frames = int(idx_arr.size)
    sensor_tag = "Bayer" if is_color else "Mono"

    if kernel == "gaussian":
        # Tightest sigma keeping weight CV <= 0.13 and minimum relative weight >= 0.25
        floor_sig = 0.35 if (is_color and scale >= 1.8) else 0.30
        if scale >= 2.5:
            floor_sig = max(floor_sig, 0.40 if is_color else 0.35)
        candidates = [s for s in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.95) if s >= floor_sig - 1e-6]
        chosen_p = candidates[-1]
        chosen_cv, chosen_min = eval_gaussian(chosen_p)
        low_dither = True
        for s in candidates:
            cv, min_rel = eval_gaussian(s)
            if min_rel >= 0.25 and cv <= 0.13:
                chosen_p, chosen_cv, chosen_min = s, cv, min_rel
                low_dither = False
                break
        if low_dither and chosen_min < 0.05:
            note = "亚像素抖动较少，已加大 σ 防空洞"
        else:
            note = "零空洞 · 平滑抗网格"
        reason = f"推荐 Gaussian σ={chosen_p:.2f} ({n_frames}帧 {sensor_tag} {scale:.1f}× · 预计 CV={chosen_cv:.2f} · {note})"
        return KernelRecommendation("gaussian", float(chosen_p), chosen_cv, chosen_min, reason)
    else:
        floor_pf = 0.60 if (is_color and scale >= 1.8) else 0.55
        if scale >= 2.5:
            floor_pf = max(floor_pf, 0.75)
        candidates = [p for p in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.15) if p >= floor_pf - 1e-6]
        chosen_p = candidates[-1]
        chosen_cv, chosen_min = eval_square(chosen_p)
        low_dither = True
        for p in candidates:
            cv, min_rel = eval_square(p)
            if min_rel >= 0.20 and cv <= 0.21:
                chosen_p, chosen_cv, chosen_min = p, cv, min_rel
                low_dither = False
                break
        if low_dither and chosen_min < 0.05:
            note = "亚像素抖动较少，已加大 pixfrac 防空洞"
        else:
            note = "零空洞 · 高锐度重叠"
        reason = f"推荐 Square pixfrac={chosen_p:.2f} ({n_frames}帧 {sensor_tag} {scale:.1f}× · 预计 CV={chosen_cv:.2f} · {note})"
        return KernelRecommendation("square", float(chosen_p), chosen_cv, chosen_min, reason)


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


def _detect_point_source_fwhm(L: np.ndarray, scale: float) -> Optional[Tuple[float, str]]:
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

    r_loc = max(3, int(round(2.5 * scale)))
    thr = bg_med + max(10.0 * sigma_bg, 0.0012 * (pk_global - bg_med))
    cand = L_sm > thr
    cand[:margin, :] = False
    cand[h - margin :, :] = False
    cand[:, :margin] = False
    cand[:, w - margin :] = False
    ys_c, xs_c = np.where(cand)
    if ys_c.size == 0:
        return None

    peaks = []
    for y_v, x_v in zip(ys_c, xs_c):
        y_i, x_i = int(y_v), int(x_v)
        v_c = float(L_sm[y_i, x_i])
        win = L_sm[y_i - r_loc : y_i + r_loc + 1, x_i - r_loc : x_i + r_loc + 1]
        if v_c >= float(win.max()):
            # Filter out flat plateaus / saturated cores before sorting & slicing top 40 peaks
            win3 = L_sm[y_i - 1 : y_i + 2, x_i - 1 : x_i + 2]
            if int(np.sum(win3 >= 0.995 * v_c)) < 4:
                peaks.append((v_c, y_i, x_i))
    peaks.sort(reverse=True)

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
        est = float(np.clip(f["fwhm"], 1.5 * scale * 0.6, 8.0 * scale))
        detail = f"点源实测 (x={px}, y={py}, {f['fwhm_maj']:.2f}×{f['fwhm_min']:.2f} px, R²={f['r2']:.4f})"
        return est, detail

    best_snr = pt_hits[0][0]
    top = [h_i for h_i in pt_hits if h_i[0] >= 0.35 * best_snr][:5]
    med = float(np.median([h_i[3]["fwhm"] for h_i in top]))
    est = float(np.clip(med, 1.5 * scale * 0.6, 8.0 * scale))
    detail = f"点源实测 ({len(top)} 颗星/卫星, 中值 {med:.2f} px)"
    return est, detail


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


def _measure_edge_normal_fwhm(L: np.ndarray, scale: float) -> Optional[Tuple[float, str]]:
    """Tier 2: NMS bicubic outer-edge-normal LSF FWHM measurement."""
    h, w = L.shape
    half_len = min(max(6.0, 5.0 * scale), min(h, w) * 0.25)
    edge_margin = int(math.ceil(half_len)) + 2
    if h < 2 * edge_margin + 4 or w < 2 * edge_margin + 4:
        return None

    in_m = max(4, min(8, min(h, w) // 8))
    L_in = L[in_m : h - in_m, in_m : w - in_m]
    bg_med = float(np.median(L_in))
    dark_floor = min(bg_med, float(np.percentile(L_in, 5)))
    pk_global = float(L_in.max())
    if pk_global <= dark_floor + 1e-12:
        return None

    gy = 0.5 * (L[2:, 1:-1] - L[:-2, 1:-1])
    gx = 0.5 * (L[1:-1, 2:] - L[1:-1, :-2])
    gmag = np.hypot(gx, gy)
    gmax = float(gmag.max())
    if gmax <= 1e-12:
        return None

    ey_all, ex_all = np.where(gmag > 0.30 * gmax)
    if ey_all.size == 0:
        return None

    ds = 0.25
    s_grid = np.arange(-half_len, half_len + 0.01, ds)
    bg_samples = max(6, len(s_grid) // 8)
    ofw = []
    gm_h, gm_w = gmag.shape

    for ey_i, ex_i in zip(ey_all, ex_all):
        ei_y, ei_x = int(ey_i), int(ex_i)
        ey, ex = ei_y + 1, ei_x + 1
        if ey < edge_margin or ey >= h - edge_margin or ex < edge_margin or ex >= w - edge_margin:
            continue

        gm = float(gmag[ei_y, ei_x])
        ny, nx = float(gy[ei_y, ei_x]) / gm, float(gx[ei_y, ei_x]) / gm
        py_f, px_f = int(round(ei_y + ny)), int(round(ei_x + nx))
        py_b, px_b = int(round(ei_y - ny)), int(round(ei_x - nx))
        if (
            0 <= py_f < gm_h and 0 <= px_f < gm_w and gm < float(gmag[py_f, px_f])
        ) or (
            0 <= py_b < gm_h and 0 <= px_b < gm_w and gm < float(gmag[py_b, px_b])
        ):
            continue

        prof = _bicubic_sample_2d(L, ey + s_grid * ny, ex + s_grid * nx)
        if float(prof[:bg_samples].min()) > dark_floor + 0.08 * (pk_global - dark_floor):
            continue

        dprof = (prof[2:] - prof[:-2]) / (2.0 * ds)
        c_idx = len(dprof) // 2
        w_lo = max(1, c_idx - 4)
        w_hi = min(len(dprof) - 1, c_idx + 5)
        if w_hi <= w_lo:
            continue
        i = w_lo + int(np.argmax(dprof[w_lo:w_hi]))
        if abs(i - c_idx) > 2:
            continue

        y_m, y_0, y_p = float(dprof[i - 1]), float(dprof[i]), float(dprof[i + 1])
        denom = y_m - 2.0 * y_0 + y_p
        delta = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
        i_sub = i + delta
        pk = y_0 - 0.25 * (y_m - y_p) * delta
        if pk <= 0.25 * gmax:
            continue

        half = 0.5 * pk
        l = i
        while l > 0 and dprof[l] > half:
            l -= 1
        if l == 0:
            continue
        xl = l + (half - float(dprof[l])) / max(float(dprof[l + 1] - dprof[l]), 1e-12)
        fw_raw = 2.0 * (i_sub - xl) * ds
        fw_corr = math.sqrt(max(fw_raw * fw_raw - 0.34 * 0.34, 0.25))
        ofw.append(fw_corr)

    if len(ofw) < 8:
        return None
    est = float(np.clip(float(np.percentile(ofw, 35)), 1.5 * scale * 0.6, 8.0 * scale))
    return est, f"边缘法线实测 ({len(ofw)} 处外缘法线切片)"


def _measure_empirical_fwhm(
    img_0to1: np.ndarray, is_color: bool, scale: float, kernel: str, param: float
) -> Tuple[float, str, str]:
    """
    Estimate effective PSF FWHM (in output drizzled pixels) via a 3-tier hierarchy:
      1. Isolated point-source 2D elliptical Gaussian fit (moons/stars)
      2. NMS bicubic outer-edge-normal LSF measurement
      3. Theoretical pixel + drop kernel floor
    """
    L = img_0to1.mean(axis=-1) if is_color and img_0to1.ndim == 3 else img_0to1
    L = np.asarray(L, dtype=np.float64)

    pt_res = _detect_point_source_fwhm(L, scale)
    if pt_res is not None:
        return pt_res[0], "point_source", pt_res[1]

    edge_res = _measure_edge_normal_fwhm(L, scale)
    if edge_res is not None:
        return edge_res[0], "edge_normal", edge_res[1]

    sig_pix = scale / math.sqrt(12.0)
    sig_k = (param * scale) if kernel == "gaussian" else (param * scale / math.sqrt(12.0))
    est = float(2.354820045 * math.hypot(sig_pix, sig_k))
    return est, "theoretical", "理论像元+核下限估算"


def _run_lunar_multi_ap_drizzle(
    dataset: ExtractedDataset,
    align_res: AlignmentResult,
    selected_indices: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    scale: float,
    out_h: int,
    out_w: int,
    kernel: str,
    param: float,
    use_flux_norm: bool,
    use_quality_weights: bool,
    use_rgb_align: bool,
    derot_rate_deg_per_min: float,
    epoch_offset_deg: float,
    keep_frac: Optional[float],
    report: Callable[[int, str], None],
    cancel_flag: Optional[Callable[[], bool]],
) -> DrizzleResult:
    """Multi-AP seamless Hann-blended Bayer/Mono Drizzle for lunar/solar surfaces."""
    lunar = align_res.lunar_ap
    assert lunar is not None

    n_ch = 3 if is_color else 1
    ch, cw = dataset.crop_h, dataset.crop_w
    out_cy, out_cx = out_h / 2.0, out_w / 2.0

    inc_idx = np.where(dataset.included)[0]
    if keep_frac is None:
        eff_keep_frac = float(len(selected_indices)) / max(float(inc_idx.size), 1.0)
    else:
        eff_keep_frac = float(np.clip(keep_frac, 0.01, 1.0))

    if is_color and use_rgb_align:
        disp_scale = scale / 2.0
        rgb_shifts = {
            0: (align_res.rgb_offsets_2x[0][0] * disp_scale, align_res.rgb_offsets_2x[0][1] * disp_scale),
            1: (0.0, 0.0),
            2: (align_res.rgb_offsets_2x[2][0] * disp_scale, align_res.rgb_offsets_2x[2][1] * disp_scale),
        }
    else:
        rgb_shifts = {c: (0.0, 0.0) for c in range(n_ch)}

    inc_ts = dataset.timestamps_sec[dataset.included]
    t_mid = 0.5 * (float(inc_ts.min()) + float(inc_ts.max())) if inc_ts.size > 0 else 0.0
    rate_per_sec = derot_rate_deg_per_min / 60.0
    thetas_all = -rate_per_sec * (dataset.timestamps_sec - t_mid) + epoch_offset_deg
    has_rotation = bool(np.any(np.abs(thetas_all[inc_idx]) > 1e-4))

    ap_sz = lunar.ap_size
    half = ap_sz // 2
    M = len(lunar.ap_centers)

    # 2D sin^2 Hann blending weight so 50%-overlapping APs sum cleanly without seams
    h1d = np.sin(math.pi * (np.arange(ap_sz, dtype=np.float64) + 0.5) / ap_sz) ** 2
    W_ap = np.maximum(0.02, np.outer(h1d, h1d))

    if is_color:
        r_m, g_m, b_m = bayer_masks(ap_sz, ap_sz, bayer_pattern)
        ch_masks_ap = [r_m.astype(np.float64) * W_ap, g_m.astype(np.float64) * W_ap, b_m.astype(np.float64) * W_ap]
    else:
        ch_masks_ap = [W_ap]

    dx_frame = (align_res.shifts_xy[:, 0] - dataset.origins[:, 0]) - (cw / 2.0)
    dy_frame = (align_res.shifts_xy[:, 1] - dataset.origins[:, 1]) - (ch / 2.0)
    ap_offs = np.arange(ap_sz, dtype=np.float64)

    num = np.zeros((out_h, out_w, n_ch), dtype=np.float64)
    den = np.zeros((out_h, out_w, n_ch), dtype=np.float64)
    used_frame_set: set[int] = set()

    half_drop = 0.5 * scale * param
    sig_out = scale * param
    pad_out = int(math.ceil((half + 5.0) * scale + 2.5 * scale * max(param, 1.0) + 4.0))

    if has_rotation:
        yy_ap, xx_ap = np.mgrid[0:ap_sz, 0:ap_sz]
        if is_color:
            r_m, g_m, b_m = bayer_masks(ap_sz, ap_sz, bayer_pattern)
            masks_bool = [r_m, g_m, b_m]
        else:
            masks_bool = [np.ones((ap_sz, ap_sz), dtype=bool)]
        ch_coords = [(yy_ap[mb].astype(np.float64), xx_ap[mb].astype(np.float64), W_ap[mb], mb) for mb in masks_bool]
        num_flat = np.zeros((n_ch, out_h * out_w), dtype=np.float64)
        den_flat = np.zeros((n_ch, out_h * out_w), dtype=np.float64)
        if kernel == "gaussian":
            inv_2sig2 = 0.5 / (sig_out * sig_out)
            rad_px = int(math.ceil(2.5 * sig_out))
            r_lim2 = (2.5 * sig_out) ** 2
        else:
            rad_px = int(math.ceil(half_drop * math.sqrt(2.0) + 0.5))
        offsets = [(dy, dx) for dy in range(-rad_px, rad_px + 1) for dx in range(-rad_px, rad_px + 1)]

    report(8, f"月面多点 AP Drizzle ({M} 个 AP, 局部保留 Top {int(round(eff_keep_frac * 100))}% )...")

    for m in range(M):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        cand = inc_idx[lunar.ap_valid[m, inc_idx]]
        if cand.size == 0:
            continue
        n_keep_ap = max(1, int(round(cand.size * eff_keep_frac)))
        if n_keep_ap < cand.size:
            q_cand = lunar.ap_quality[m, cand]
            top_pos = np.argsort(q_cand)[-n_keep_ap:]
            top_cand = cand[np.sort(top_pos)]
        else:
            top_cand = cand
        for k in top_cand:
            used_frame_set.add(int(k))

        ax, ay = float(lunar.ap_centers[m, 0]), float(lunar.ap_centers[m, 1])
        if use_quality_weights:
            qs = lunar.ap_quality[m, top_cand]
            iqr_q = max(float(np.percentile(qs, 75) - np.percentile(qs, 25)), 1e-6)
            fw_arr = np.clip(1.0 + 0.35 * ((qs - float(np.median(qs))) / iqr_q), 0.4, 1.8)
        else:
            fw_arr = np.ones(len(top_cand), dtype=np.float64)

        fs_arr = align_res.alphas[top_cand] if use_flux_norm else np.ones(len(top_cand), dtype=np.float64)
        fs_arr = np.maximum(fs_arr, 1e-3)

        if not has_rotation:
            out_ap_x = (ax - cw / 2.0) * scale + out_cx
            out_ap_y = (ay - ch / 2.0) * scale + out_cy
            ox0 = max(0, int(math.floor(out_ap_x)) - pad_out)
            ox1 = min(out_w, int(math.ceil(out_ap_x)) + pad_out + 1)
            oy0 = max(0, int(math.floor(out_ap_y)) - pad_out)
            oy1 = min(out_h, int(math.ceil(out_ap_y)) + pad_out + 1)
            if ox1 <= ox0 or oy1 <= oy0:
                continue

            Y_grid = np.arange(oy0, oy1, dtype=np.float64)[None, :]
            X_grid = np.arange(ox0, ox1, dtype=np.float64)[None, :]

            for j, k in enumerate(top_cand):
                fw = float(fw_arr[j])
                fs = float(fs_arr[j])
                kx_k = ax + float(dx_frame[k]) + float(lunar.ap_shifts[m, k, 0])
                ky_k = ay + float(dy_frame[k]) + float(lunar.ap_shifts[m, k, 1])
                px0 = max(0, min(cw - ap_sz, int(round((kx_k - half) / 2.0)) * 2))
                py0 = max(0, min(ch - ap_sz, int(round((ky_k - half) / 2.0)) * 2))
                patch_ap = dataset.crops[k, py0 : py0 + ap_sz, px0 : px0 + ap_sz].astype(np.float64) / fs

                x_in = (ax - cw / 2.0) + (px0 + ap_offs - kx_k)
                y_in = (ay - ch / 2.0) + (py0 + ap_offs - ky_k)

                for c in range(n_ch):
                    dx_c, dy_c = rgb_shifts[c]
                    yc_out = y_in * scale + out_cy - dy_c
                    xc_out = x_in * scale + out_cx - dx_c
                    if kernel == "square":
                        Oy = np.maximum(0.0, np.minimum(yc_out[:, None] + half_drop, Y_grid + 0.5) - np.maximum(yc_out[:, None] - half_drop, Y_grid - 0.5))
                        Ox = np.maximum(0.0, np.minimum(xc_out[:, None] + half_drop, X_grid + 0.5) - np.maximum(xc_out[:, None] - half_drop, X_grid - 0.5))
                    else:
                        dy_m = np.abs(Y_grid - yc_out[:, None])
                        dx_m = np.abs(X_grid - xc_out[:, None])
                        Oy = np.where(dy_m <= 2.5 * sig_out, np.exp(-0.5 * (dy_m / sig_out) ** 2), 0.0)
                        Ox = np.where(dx_m <= 2.5 * sig_out, np.exp(-0.5 * (dx_m / sig_out) ** 2), 0.0)

                    m_w = ch_masks_ap[c]
                    num[oy0:oy1, ox0:ox1, c] += fw * (Oy.T @ (patch_ap * m_w) @ Ox)
                    den[oy0:oy1, ox0:ox1, c] += fw * (Oy.T @ m_w @ Ox)
        else:
            for j, k in enumerate(top_cand):
                fw = float(fw_arr[j])
                fs = float(fs_arr[j])
                kx_k = ax + float(dx_frame[k]) + float(lunar.ap_shifts[m, k, 0])
                ky_k = ay + float(dy_frame[k]) + float(lunar.ap_shifts[m, k, 1])
                px0 = max(0, min(cw - ap_sz, int(round((kx_k - half) / 2.0)) * 2))
                py0 = max(0, min(ch - ap_sz, int(round((ky_k - half) / 2.0)) * 2))
                patch_ap = dataset.crops[k, py0 : py0 + ap_sz, px0 : px0 + ap_sz].astype(np.float64) / fs
                th = math.radians(float(thetas_all[k]))
                ct, st = math.cos(th), math.sin(th)
                for c in range(n_ch):
                    ys_c, xs_c, w_c, mb = ch_coords[c]
                    vals = patch_ap[mb] * fw
                    wv = w_c * fw
                    dx_disp, dy_disp = rgb_shifts[c]
                    dx_in = (ax - cw / 2.0) + (px0 + xs_c - kx_k) - (dx_disp / scale)
                    dy_in = (ay - ch / 2.0) + (py0 + ys_c - ky_k) - (dy_disp / scale)
                    xc = (ct * dx_in - st * dy_in) * scale + out_cx
                    yc = (st * dx_in + ct * dy_in) * scale + out_cy
                    ix0 = np.rint(xc).astype(np.int32)
                    iy0 = np.rint(yc).astype(np.int32)
                    for ody, odx in offsets:
                        tx = ix0 + odx
                        ty = iy0 + ody
                        inb = (tx >= 0) & (tx < out_w) & (ty >= 0) & (ty < out_h)
                        if not np.any(inb):
                            continue
                        ddx = tx[inb] - xc[inb]
                        ddy = ty[inb] - yc[inb]
                        if kernel == "gaussian":
                            r2 = ddx * ddx + ddy * ddy
                            w = np.where(r2 <= r_lim2, np.exp(-r2 * inv_2sig2), 0.0) * wv[inb]
                        else:
                            u = ct * ddx + st * ddy
                            v = -st * ddx + ct * ddy
                            wx = np.maximum(0.0, np.minimum(u + half_drop, 0.5) - np.maximum(u - half_drop, -0.5))
                            wy = np.maximum(0.0, np.minimum(v + half_drop, 0.5) - np.maximum(v - half_drop, -0.5))
                            w = wx * wy * wv[inb]
                        flat = ty[inb] * out_w + tx[inb]
                        num_flat[c] += np.bincount(flat, weights=w * vals[inb], minlength=out_h * out_w)
                        den_flat[c] += np.bincount(flat, weights=w, minlength=out_h * out_w)

        if (m + 1) % max(1, M // 15) == 0 or (m + 1) == M:
            report(12 + int(80 * (m + 1) / M), f"月面 AP 重建进度 {m + 1} / {M} 区块...")

    if has_rotation:
        num = num_flat.reshape((n_ch, out_h, out_w)).transpose(1, 2, 0)
        den = den_flat.reshape((n_ch, out_h, out_w)).transpose(1, 2, 0)

    out_adu = np.zeros_like(num)
    nz = den > 1e-12
    out_adu[nz] = num[nz] / den[nz]
    img_0to1 = out_adu / max(dataset.raw_max, 1e-6)

    my = max(4, out_h // 8)
    mx = max(4, out_w // 8)
    c_den = den[my : out_h - my, mx : out_w - mx]
    ch_names = ("R", "G", "B") if is_color else ("Mono",)
    stats: Dict[str, dict] = {}
    for c, cname in enumerate(ch_names):
        w_c = c_den[:, :, c]
        stats[cname] = {
            "min": float(w_c.min()),
            "mean": float(w_c.mean()),
            "cv": float(w_c.std() / max(w_c.mean(), 1e-9)),
            "zeros": int(np.sum(w_c <= 1e-12)),
        }

    img_out = img_0to1[:, :, 0] if not is_color else img_0to1
    den_out = den[:, :, 0] if not is_color else den
    est_fwhm, est_method, est_detail = _measure_empirical_fwhm(img_out, is_color, scale, kernel, param)
    n_used = max(len(used_frame_set), int(len(selected_indices)))
    report(100, f"月面多点 AP Drizzle 完成 ({M} 区块)，PSF ≈ {est_fwhm:.2f} px ({est_detail})")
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
        is_color=is_color,
        est_fwhm_method=est_method,
        est_fwhm_detail=est_detail,
        out_h=int(out_h),
        out_w=int(out_w),
    )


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
) -> DrizzleResult:
    """
    Execute exact single-pass Bayer or Mono Drizzle reconstruction (supporting rectangular frames & Lunar Multi-AP).

    Coordinate convention:
      All crops and outputs are TOP-DOWN.
      Input pixel (y_loc, x_loc) relative to frame center (cy_l, cx_l):
        1. Subtract sensor-fixed atmospheric RGB dispersion (if color & use_rgb_align)
        2. Apply per-frame Alt-Az derotation + epoch rotation angle theta_k
        3. Scale by `scale` onto output pixel coordinates centered at (out_w/2, out_h/2)
    """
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
        return _run_lunar_multi_ap_drizzle(
            dataset,
            align_res,
            idx_arr,
            is_color,
            bayer_pattern,
            scale=scale,
            out_h=out_h,
            out_w=out_w,
            kernel=kernel,
            param=param,
            use_flux_norm=use_flux_norm,
            use_quality_weights=use_quality_weights,
            use_rgb_align=use_rgb_align,
            derot_rate_deg_per_min=derot_rate_deg_per_min,
            epoch_offset_deg=epoch_offset_deg,
            keep_frac=keep_frac,
            report=report,
            cancel_flag=cancel_flag,
        )

    n_ch = 3 if is_color else 1
    ch = dataset.crop_h
    cw = dataset.crop_w
    out_cy = out_h / 2.0
    out_cx = out_w / 2.0

    # Per-frame weights
    if use_quality_weights:
        qs = align_res.quality_score[idx_arr]
        # Map quality score smoothly into [0.4, 1.8]
        q_norm = np.clip(1.0 + 0.35 * (qs - float(np.median(qs))), 0.4, 1.8)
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

    report(5, f"开始 {'Bayer' if is_color else 'Mono'} {scale:.1f}× Drizzle ({len(idx_arr)} 帧, {out_w}×{out_h}, {kernel}, param={param:.2f})...")

    if not has_rotation:
        # Ultra-fast separable outer-product path (Oy.T @ val @ Ox)
        num = np.zeros((out_h, out_w, n_ch), dtype=np.float64)
        den = np.zeros((out_h, out_w, n_ch), dtype=np.float64)

        ys_loc = np.arange(ch, dtype=np.float64)
        xs_loc = np.arange(cw, dtype=np.float64)
        Y_grid = np.arange(out_h, dtype=np.float64)[None, :]
        X_grid = np.arange(out_w, dtype=np.float64)[None, :]
        half_drop = 0.5 * scale * param
        sig_out = scale * param

        if is_color:
            r_m, g_m, b_m = bayer_masks(ch, cw, bayer_pattern)
            ch_masks_f = [r_m.astype(np.float64), g_m.astype(np.float64), b_m.astype(np.float64)]
        else:
            ch_masks_f = [np.ones((ch, cw), dtype=np.float64)]

        step_rep = max(1, len(idx_arr) // 20)
        for j, k in enumerate(idx_arr):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            fw = float(q_norm[j])
            fs = float(flux_scales[j])
            x0, y0 = int(dataset.origins[k, 0]), int(dataset.origins[k, 1])
            cx_l = align_res.shifts_xy[k, 0] - x0
            cy_l = align_res.shifts_xy[k, 1] - y0
            patch = subtract_bg_crop(dataset.crops[k], dataset.bg_vals[k], is_color, bayer_pattern) / fs
            sm = dataset.static_masks[k].astype(np.float64) if dataset.static_masks is not None else 1.0

            for c in range(n_ch):
                dx_c, dy_c = rgb_shifts[c]
                yc_out = (ys_loc - cy_l) * scale + out_cy - dy_c
                xc_out = (xs_loc - cx_l) * scale + out_cx - dx_c
                if kernel == "square":
                    Oy = np.maximum(0.0, np.minimum(yc_out[:, None] + half_drop, Y_grid + 0.5) - np.maximum(yc_out[:, None] - half_drop, Y_grid - 0.5))
                    Ox = np.maximum(0.0, np.minimum(xc_out[:, None] + half_drop, X_grid + 0.5) - np.maximum(xc_out[:, None] - half_drop, X_grid - 0.5))
                elif kernel == "gaussian":
                    dy_m = np.abs(Y_grid - yc_out[:, None])
                    dx_m = np.abs(X_grid - xc_out[:, None])
                    Oy = np.where(dy_m <= 2.5 * sig_out, np.exp(-0.5 * (dy_m / sig_out) ** 2), 0.0)
                    Ox = np.where(dx_m <= 2.5 * sig_out, np.exp(-0.5 * (dx_m / sig_out) ** 2), 0.0)
                else:
                    raise ValueError(f"Unsupported kernel: {kernel}")

                m = ch_masks_f[c] * sm
                num[:, :, c] += fw * (Oy.T @ (patch * m) @ Ox)
                den[:, :, c] += fw * (Oy.T @ m @ Ox)

            if (j + 1) % step_rep == 0 or j + 1 == len(idx_arr):
                report(10 + int(82 * (j + 1) / len(idx_arr)), f"Drizzle 投影进度 {j + 1} / {len(idx_arr)} 帧...")
    else:
        # Full 2D rotated vectorized splatting path (handles arbitrary per-frame Alt-Az derotation!)
        yy_l, xx_l = np.mgrid[0:ch, 0:cw]
        if is_color:
            r_m, g_m, b_m = bayer_masks(ch, cw, bayer_pattern)
            masks_bool = [r_m, g_m, b_m]
        else:
            masks_bool = [np.ones((ch, cw), dtype=bool)]

        ch_coords = [(yy_l[m].astype(np.float64), xx_l[m].astype(np.float64), m) for m in masks_bool]
        num_flat = np.zeros((n_ch, out_h * out_w), dtype=np.float64)
        den_flat = np.zeros((n_ch, out_h * out_w), dtype=np.float64)

        if kernel == "gaussian":
            sig_out = scale * param
            inv_2sig2 = 0.5 / (sig_out * sig_out)
            rad_px = int(math.ceil(2.5 * sig_out))
            r_lim2 = (2.5 * sig_out) ** 2
            offsets = [(dy, dx) for dy in range(-rad_px, rad_px + 1) for dx in range(-rad_px, rad_px + 1)]
        elif kernel == "square":
            half_drop = 0.5 * scale * param
            rad_px = int(math.ceil(half_drop * math.sqrt(2.0) + 0.5))
            offsets = [(dy, dx) for dy in range(-rad_px, rad_px + 1) for dx in range(-rad_px, rad_px + 1)]
        else:
            raise ValueError(f"Unsupported kernel: {kernel}")

        batch_sz = max(2, min(96, int(96 * (128.0 / max(ch, cw, 64)) ** 2)))
        for b0 in range(0, len(idx_arr), batch_sz):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            b1 = min(len(idx_arr), b0 + batch_sz)
            b_idx = idx_arr[b0:b1]

            patches = subtract_bg_batch(dataset.crops[b_idx], dataset.bg_vals[b_idx], is_color, bayer_pattern)
            patches /= flux_scales[b0:b1, None, None]
            fw_b = q_norm[b0:b1, None]

            cx_l = (align_res.shifts_xy[b_idx, 0] - dataset.origins[b_idx, 0])[:, None]
            cy_l = (align_res.shifts_xy[b_idx, 1] - dataset.origins[b_idx, 1])[:, None]
            th = np.deg2rad(thetas_deg[b0:b1])[:, None]
            ct, st = np.cos(th), np.sin(th)

            for c in range(n_ch):
                ys_c, xs_c, m_c = ch_coords[c]
                vals = patches[:, m_c] * fw_b
                if dataset.static_masks is not None:
                    w_valid = dataset.static_masks[b_idx][:, m_c].astype(np.float64) * fw_b
                else:
                    w_valid = np.broadcast_to(fw_b, vals.shape).copy()

                dx_disp, dy_disp = rgb_shifts[c]
                dx_in = (xs_c[None, :] - cx_l) - (dx_disp / scale)
                dy_in = (ys_c[None, :] - cy_l) - (dy_disp / scale)
                x_rot = ct * dx_in - st * dy_in
                y_rot = st * dx_in + ct * dy_in
                xc = x_rot * scale + out_cx
                yc = y_rot * scale + out_cy

                margin = rad_px + 1.5
                in_view = (xc >= -margin) & (xc < out_w + margin) & (yc >= -margin) & (yc < out_h + margin)
                if not np.any(in_view):
                    continue

                xc_f = xc[in_view]
                yc_f = yc[in_view]
                val_f = vals[in_view]
                wv_f = w_valid[in_view]
                ix0_f = np.rint(xc_f).astype(np.int32)
                iy0_f = np.rint(yc_f).astype(np.int32)

                if kernel == "square":
                    ct_f = np.broadcast_to(ct, xc.shape)[in_view]
                    st_f = np.broadcast_to(st, xc.shape)[in_view]

                for ody, odx in offsets:
                    tx = ix0_f + odx
                    ty = iy0_f + ody
                    inb = (tx >= 0) & (tx < out_w) & (ty >= 0) & (ty < out_h)
                    if not np.any(inb):
                        continue
                    tx_i = tx[inb]
                    ty_i = ty[inb]
                    ddx = tx_i - xc_f[inb]
                    ddy = ty_i - yc_f[inb]
                    if kernel == "gaussian":
                        r2 = ddx * ddx + ddy * ddy
                        w = np.where(r2 <= r_lim2, np.exp(-r2 * inv_2sig2), 0.0) * wv_f[inb]
                    else:
                        u = ct_f[inb] * ddx + st_f[inb] * ddy
                        v = -st_f[inb] * ddx + ct_f[inb] * ddy
                        wx = np.maximum(0.0, np.minimum(u + half_drop, 0.5) - np.maximum(u - half_drop, -0.5))
                        wy = np.maximum(0.0, np.minimum(v + half_drop, 0.5) - np.maximum(v - half_drop, -0.5))
                        w = wx * wy * wv_f[inb]

                    flat = ty_i * out_w + tx_i
                    num_flat[c] += np.bincount(flat, weights=w * val_f[inb], minlength=out_h * out_w)
                    den_flat[c] += np.bincount(flat, weights=w, minlength=out_h * out_w)

            report(10 + int(82 * b1 / len(idx_arr)), f"消场旋 Drizzle 投影 {b1} / {len(idx_arr)} 帧...")

        num = num_flat.reshape((n_ch, out_h, out_w)).transpose(1, 2, 0)
        den = den_flat.reshape((n_ch, out_h, out_w)).transpose(1, 2, 0)

    out_adu = np.zeros_like(num)
    nz = den > 1e-12
    out_adu[nz] = num[nz] / den[nz]
    img_0to1 = out_adu / max(dataset.raw_max, 1e-6)

    # Weight statistics in central 75% region (avoiding outermost shift boundary)
    my = max(4, out_h // 8)
    mx = max(4, out_w // 8)
    c_den = den[my : out_h - my, mx : out_w - mx]
    ch_names = ("R", "G", "B") if is_color else ("Mono",)
    stats: Dict[str, dict] = {}
    for c, cname in enumerate(ch_names):
        w_c = c_den[:, :, c]
        stats[cname] = {
            "min": float(w_c.min()),
            "mean": float(w_c.mean()),
            "cv": float(w_c.std() / max(w_c.mean(), 1e-9)),
            "zeros": int(np.sum(w_c <= 1e-12)),
        }

    if not is_color:
        img_out = img_0to1[:, :, 0]
        den_out = den[:, :, 0]
    else:
        img_out = img_0to1
        den_out = den

    est_fwhm, est_method, est_detail = _measure_empirical_fwhm(img_out, is_color, scale, kernel, param)
    report(100, f"Drizzle 完成！有效叠加 {len(idx_arr)} 帧，PSF ≈ {est_fwhm:.2f} px ({est_detail})")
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
        is_color=is_color,
        est_fwhm_method=est_method,
        est_fwhm_detail=est_detail,
        out_h=int(out_h),
        out_w=int(out_w),
    )
