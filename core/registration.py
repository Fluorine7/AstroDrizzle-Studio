"""Vectorized subpixel registration (Bayer-exact or Mono), matched-filter quality scoring, and RGB dispersion."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .extractor import ExtractedDataset, _phase_corr_2d
from .io_formats import bayer_channel_slices, bayer_masks, quick_debayer

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class LunarAPData:
    ap_centers: np.ndarray       # (M, 2) (ax, ay) in reference crop coordinates
    ap_size: int                 # even raw AP patch size
    ap_shifts: np.ndarray        # (M, N, 2) local subpixel warp (dx, dy) in raw px relative to global shift
    ap_quality: np.ndarray       # (M, N) per-AP Bayer-safe local sharpness
    ap_valid: np.ndarray         # (M, N) bool AP visibility mask
    ref_frame_idx: int
    has_texture: np.ndarray      # (M,) bool


@dataclass
class AlignmentResult:
    shifts_xy: np.ndarray        # (N, 2) global top-down subpixel centers (cx, cy)
    alphas: np.ndarray           # (N,) normalized photometric flux scale factors
    q_sharp: np.ndarray          # (N,) noise-unbiased matched-filter optical sharpness
    nrmse: np.ndarray            # (N,) normalized model residual error
    quality_score: np.ndarray    # (N,) combined ranking score (higher = sharper/cleaner)
    rgb_offsets_2x: dict         # {0: (dx_r, dy_r), 1: (0, 0), 2: (dx_b, dy_b)} in 2x output pixels
    reference_model: np.ndarray  # (M, M, 3) or (M, M, 1)
    lunar_ap: Optional[LunarAPData] = None


def subtract_bg_crop(
    crop: np.ndarray,
    bg_row: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
) -> np.ndarray:
    """Subtract per-Bayer-channel (or mono) sky median from a TOP-DOWN even-origin crop."""
    out = crop.astype(np.float64)
    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        for idx_c, key in enumerate(("R", "G1", "G2", "B")):
            dy, dx = slices[key]
            out[dy::2, dx::2] -= bg_row[idx_c]
    else:
        out -= bg_row[0]
    return out


def subtract_bg_batch(
    crops_batch: np.ndarray,
    bg_batch: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
) -> np.ndarray:
    """Subtract per-Bayer-channel (or mono) sky median from a batch (M, H, W)."""
    out = crops_batch.astype(np.float64)
    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        for idx_c, key in enumerate(("R", "G1", "G2", "B")):
            dy, dx = slices[key]
            out[:, dy::2, dx::2] -= bg_batch[:, idx_c][:, None, None]
    else:
        out -= bg_batch[:, 0][:, None, None]
    return out


def _sample_bilinear_batch(img_2d: np.ndarray, y_coords: np.ndarray, x_coords: np.ndarray) -> np.ndarray:
    h, w = img_2d.shape
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    wy = y_coords - y0
    wx = x_coords - x0
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    return (
        (1.0 - wy) * (1.0 - wx) * img_2d[y0c, x0c]
        + (1.0 - wy) * wx * img_2d[y0c, x1c]
        + wy * (1.0 - wx) * img_2d[y1c, x0c]
        + wy * wx * img_2d[y1c, x1c]
    )


def _quick_drizzle_model(
    dataset: ExtractedDataset,
    shifts_xy: np.ndarray,
    alphas: np.ndarray,
    indices: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    out_size: int,
    pixfrac: float = 0.80,
) -> np.ndarray:
    """Fast 2x separable square drizzle to build alignment reference model."""
    scale = 2.0
    out_center = out_size / 2.0
    half_drop = 0.5 * scale * pixfrac
    ch = dataset.crop_h
    cw = dataset.crop_w
    n_ch = 3 if is_color else 1

    num = np.zeros((out_size, out_size, n_ch), dtype=np.float64)
    den = np.zeros((out_size, out_size, n_ch), dtype=np.float64)

    ys_loc = np.arange(ch, dtype=np.float64)
    xs_loc = np.arange(cw, dtype=np.float64)
    Y_grid = np.arange(out_size, dtype=np.float64)[None, :]
    X_grid = np.arange(out_size, dtype=np.float64)[None, :]

    if is_color:
        r_m, g_m, b_m = bayer_masks(ch, cw, bayer_pattern)
        ch_masks_f = [r_m.astype(np.float64), g_m.astype(np.float64), b_m.astype(np.float64)]
    else:
        ch_masks_f = [np.ones((ch, cw), dtype=np.float64)]

    for k in indices:
        x0, y0 = int(dataset.origins[k, 0]), int(dataset.origins[k, 1])
        cx_l = shifts_xy[k, 0] - x0
        cy_l = shifts_xy[k, 1] - y0
        patch = subtract_bg_crop(dataset.crops[k], dataset.bg_vals[k], is_color, bayer_pattern) / max(float(alphas[k]), 1e-3)
        sm = dataset.static_masks[k].astype(np.float64) if dataset.static_masks is not None else 1.0

        yc_out = (ys_loc - cy_l) * scale + out_center
        xc_out = (xs_loc - cx_l) * scale + out_center
        Oy = np.maximum(0.0, np.minimum(yc_out[:, None] + half_drop, Y_grid + 0.5) - np.maximum(yc_out[:, None] - half_drop, Y_grid - 0.5))
        Ox = np.maximum(0.0, np.minimum(xc_out[:, None] + half_drop, X_grid + 0.5) - np.maximum(xc_out[:, None] - half_drop, X_grid - 0.5))

        for c in range(n_ch):
            m = ch_masks_f[c] * sm
            num[:, :, c] += Oy.T @ (patch * m) @ Ox
            den[:, :, c] += Oy.T @ m @ Ox

    out = np.zeros_like(num)
    nz = den > 1e-12
    out[nz] = num[nz] / den[nz]
    return out


def _refine_shifts_batch(
    dataset: ExtractedDataset,
    shifts_xy: np.ndarray,
    alphas: np.ndarray,
    model: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    out_size: int,
    target_indices: np.ndarray,
    batch_size: int = 500,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Batched Gauss-Newton subpixel alignment in native Bayer/Mono pixel space."""
    scale = 2.0
    out_center = out_size / 2.0
    ch = dataset.crop_h
    cw = dataset.crop_w
    n_ch = 3 if is_color else 1

    grad_y = np.zeros_like(model)
    grad_x = np.zeros_like(model)
    for c in range(n_ch):
        grad_y[:, :, c] = np.gradient(model[:, :, c], axis=0)
        grad_x[:, :, c] = np.gradient(model[:, :, c], axis=1)

    if dataset.mode == "planet" and ch == cw and ch >= 96:
        box_s = min(ch - 8, 192, max(56, ((ch // 2) // 2) * 2))
        by0 = ((ch - box_s) // 4) * 2
        bx0 = ((cw - box_s) // 4) * 2
        by1 = by0 + box_s
        bx1 = bx0 + box_s
    else:
        by0, by1 = 4, ch - 4
        bx0, bx1 = 4, cw - 4

    bh = by1 - by0
    bw = bx1 - bx0
    yy, xx = np.mgrid[by0:by1, bx0:bx1]
    if is_color:
        r_m, g_m, b_m = bayer_masks(bh, bw, bayer_pattern)
        ch_bools = [r_m, g_m, b_m]
    else:
        ch_bools = [np.ones((bh, bw), dtype=bool)]

    new_shifts = shifts_xy.copy()
    new_alphas = alphas.copy()
    max_move = 0.0

    for s0 in range(0, len(target_indices), batch_size):
        b_idx = target_indices[s0 : s0 + batch_size]
        M = len(b_idx)
        obs = subtract_bg_batch(dataset.crops[b_idx, by0:by1, bx0:bx1], dataset.bg_vals[b_idx], is_color, bayer_pattern)
        if dataset.static_masks is not None:
            valid = dataset.static_masks[b_idx, by0:by1, bx0:bx1]
        else:
            valid = np.ones((M, bh, bw), dtype=bool)

        cx_l = new_shifts[b_idx, 0] - dataset.origins[b_idx, 0]
        cy_l = new_shifts[b_idx, 1] - dataset.origins[b_idx, 1]
        al = new_alphas[b_idx].copy()

        for _ in range(3):
            yo = (yy[None, :, :] - cy_l[:, None, None]) * scale + out_center
            xo = (xx[None, :, :] - cx_l[:, None, None]) * scale + out_center

            pred = np.empty_like(obs)
            dp_dcy = np.empty_like(obs)
            dp_dcx = np.empty_like(obs)
            for c in range(n_ch):
                m = ch_bools[c]
                ym, xm = yo[:, m], xo[:, m]
                pred[:, m] = _sample_bilinear_batch(model[:, :, c], ym, xm)
                dp_dcy[:, m] = -scale * _sample_bilinear_batch(grad_y[:, :, c], ym, xm)
                dp_dcx[:, m] = -scale * _sample_bilinear_batch(grad_x[:, :, c], ym, xm)

            res = obs - al[:, None, None] * pred
            # Gentle Huber downweight for cosmic/outlier pixels
            scale_r = np.maximum(0.05 * dataset.raw_max, 0.28 * np.abs(pred))
            abs_r = np.abs(res)
            w = valid.astype(np.float64)
            big = valid & (abs_r > 2.0 * scale_r)
            w[big] *= (2.0 * scale_r[big]) / np.maximum(abs_r[big], 1e-9)

            J0f = (al[:, None, None] * dp_dcx).reshape(M, -1)
            J1f = (al[:, None, None] * dp_dcy).reshape(M, -1)
            J2f = pred.reshape(M, -1)
            rf = res.reshape(M, -1)
            wf = w.reshape(M, -1)

            wJ0 = wf * J0f
            wJ1 = wf * J1f
            wJ2 = wf * J2f

            A = np.zeros((M, 3, 3), dtype=np.float64)
            A[:, 0, 0] = np.sum(wJ0 * J0f, axis=1) + 1e-6
            A[:, 0, 1] = A[:, 1, 0] = np.sum(wJ0 * J1f, axis=1)
            A[:, 0, 2] = A[:, 2, 0] = np.sum(wJ0 * J2f, axis=1)
            A[:, 1, 1] = np.sum(wJ1 * J1f, axis=1) + 1e-6
            A[:, 1, 2] = A[:, 2, 1] = np.sum(wJ1 * J2f, axis=1)
            A[:, 2, 2] = np.sum(wJ2 * J2f, axis=1) + 1e-6

            bv = np.stack([np.sum(wJ0 * rf, axis=1), np.sum(wJ1 * rf, axis=1), np.sum(wJ2 * rf, axis=1)], axis=1)
            delta = np.linalg.solve(A, bv[:, :, None])[:, :, 0]
            dcx = np.clip(delta[:, 0], -0.8, 0.8)
            dcy = np.clip(delta[:, 1], -0.8, 0.8)
            dal = np.clip(delta[:, 2], -0.2, 0.2)

            cx_l += dcx
            cy_l += dcy
            al = np.clip(al + dal, 0.25, 3.0)
            if max(float(np.max(np.abs(dcx))), float(np.max(np.abs(dcy)))) < 1e-3:
                break

        move = max(
            float(np.max(np.abs((dataset.origins[b_idx, 0] + cx_l) - new_shifts[b_idx, 0]))),
            float(np.max(np.abs((dataset.origins[b_idx, 1] + cy_l) - new_shifts[b_idx, 1]))),
        )
        max_move = max(max_move, move)
        new_shifts[b_idx, 0] = dataset.origins[b_idx, 0] + cx_l
        new_shifts[b_idx, 1] = dataset.origins[b_idx, 1] + cy_l
        new_alphas[b_idx] = al

    return new_shifts, new_alphas, max_move


def _gaussian_blur_3d(img: np.ndarray, sigma: float = 2.2) -> np.ndarray:
    r = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.zeros_like(img)
    for c in range(img.shape[2]):
        tmp = np.apply_along_axis(lambda m: np.convolve(np.pad(m, r, mode="edge"), k, mode="valid"), 0, img[:, :, c])
        out[:, :, c] = np.apply_along_axis(lambda m: np.convolve(np.pad(m, r, mode="edge"), k, mode="valid"), 1, tmp)
    return out


def _compute_matched_filter_quality(
    dataset: ExtractedDataset,
    shifts_xy: np.ndarray,
    alphas: np.ndarray,
    model: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    out_size: int,
    batch_size: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(dataset.crops)
    scale = 2.0
    out_center = out_size / 2.0
    ch = dataset.crop_h
    cw = dataset.crop_w
    n_ch = 3 if is_color else 1
    hp_model = model - _gaussian_blur_3d(model, sigma=2.2)

    if dataset.mode == "planet" and ch == cw and ch >= 96:
        box_s = min(ch - 8, 192, max(56, ((ch // 2) // 2) * 2))
        by0 = ((ch - box_s) // 4) * 2
        bx0 = ((cw - box_s) // 4) * 2
        by1 = by0 + box_s
        bx1 = bx0 + box_s
    else:
        by0, by1 = 4, ch - 4
        bx0, bx1 = 4, cw - 4

    bh = by1 - by0
    bw = bx1 - bx0
    yy, xx = np.mgrid[by0:by1, bx0:bx1]
    if is_color:
        r_m, g_m, b_m = bayer_masks(bh, bw, bayer_pattern)
        ch_bools = [r_m, g_m, b_m]
    else:
        ch_bools = [np.ones((bh, bw), dtype=bool)]

    q_sharp = np.empty(n, dtype=np.float64)
    nrmse = np.empty(n, dtype=np.float64)
    sig_thresh = max(0.015 * dataset.raw_max, 4.0)

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        M = s1 - s0
        obs = subtract_bg_batch(dataset.crops[s0:s1, by0:by1, bx0:bx1], dataset.bg_vals[s0:s1], is_color, bayer_pattern)
        valid = dataset.static_masks[s0:s1, by0:by1, bx0:bx1] if dataset.static_masks is not None else np.ones((M, bh, bw), dtype=bool)

        cx_l = shifts_xy[s0:s1, 0] - dataset.origins[s0:s1, 0]
        cy_l = shifts_xy[s0:s1, 1] - dataset.origins[s0:s1, 1]
        al = alphas[s0:s1]

        yo = (yy[None, :, :] - cy_l[:, None, None]) * scale + out_center
        xo = (xx[None, :, :] - cx_l[:, None, None]) * scale + out_center

        pred = np.empty_like(obs)
        h_s = np.empty_like(obs)
        for c in range(n_ch):
            m = ch_bools[c]
            ym, xm = yo[:, m], xo[:, m]
            pred[:, m] = _sample_bilinear_batch(model[:, :, c], ym, xm)
            h_s[:, m] = _sample_bilinear_batch(hp_model[:, :, c], ym, xm)

        obs_norm = obs / np.maximum(al[:, None, None], 1e-3)
        vf = valid.astype(np.float64)
        num = np.sum(obs_norm * h_s * vf, axis=(1, 2))
        den = np.sum(h_s * h_s * vf, axis=(1, 2)) + 1e-12
        q_sharp[s0:s1] = num / den

        mask = valid & (pred > sig_thresh)
        err2 = np.sum(((obs_norm - pred) ** 2) * mask, axis=(1, 2))
        sig2 = np.sum((pred ** 2) * mask, axis=(1, 2)) + 1e-12
        nrmse[s0:s1] = np.sqrt(err2 / sig2)

    return q_sharp, nrmse


def _fft_shift_2d(ref: np.ndarray, mov: np.ndarray, upsample: int = 50) -> Tuple[float, float]:
    h, w = ref.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    f1 = np.fft.fft2((ref - ref.mean()) * win)
    f2 = np.fft.fft2((mov - mov.mean()) * win)
    cp = f1 * np.conj(f2)
    cc = np.fft.ifft2(cp).real
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    if iy > h // 2:
        iy -= h
    if ix > w // 2:
        ix -= w
    fy, fx = np.fft.fftfreq(h), np.fft.fftfreq(w)
    sy = iy + np.linspace(-1.0, 1.0, 2 * upsample + 1)
    sx = ix + np.linspace(-1.0, 1.0, 2 * upsample + 1)
    Ey = np.exp(2j * np.pi * np.outer(sy, fy))
    Ex = np.exp(2j * np.pi * np.outer(fx, sx))
    by, bx = np.unravel_index(np.argmax((Ey @ cp @ Ex).real), (len(sy), len(sx)))
    return float(-sy[by]), float(-sx[bx])


def _extract_green_1x(raw: np.ndarray, is_color: bool, bayer_pattern: str) -> np.ndarray:
    """Return 1x full-resolution Bayer-neutral Green (or Mono) plane without R/B gain bias."""
    f = raw.astype(np.float64)
    if not is_color:
        return f
    slices = bayer_channel_slices(bayer_pattern)
    r_yx = slices["R"]
    b_yx = slices["B"]
    pad = np.pad(f, ((1, 1), (1, 1)), mode="edge")
    g_interp = 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
    out = f.copy()
    out[r_yx[0] :: 2, r_yx[1] :: 2] = g_interp[r_yx[0] :: 2, r_yx[1] :: 2]
    out[b_yx[0] :: 2, b_yx[1] :: 2] = g_interp[b_yx[0] :: 2, b_yx[1] :: 2]
    return out


def _align_lunar_surface(
    dataset: ExtractedDataset,
    is_color: bool,
    bayer_pattern: str,
    ap_size: int = 0,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> AlignmentResult:
    """
    Lunar / Solar surface registration:
      1. Select sharpest overlapping middle reference frame `k_ref`.
      2. Lock global drift shifts via mutual-overlap FFT phase correlation.
      3. Build denoised 1x Green/Mono reference surface from sharpest overlapping frames.
      4. Place 50%-overlapping AP grid; score per-AP local Bayer-safe sharpness via integral image.
      5. Run vectorized local Gauss-Newton LK seeing-warp tracking per textured AP and interpolate smooth APs.
    """
    n = len(dataset.crops)
    ch, cw = dataset.crop_h, dataset.crop_w
    inc_idx = np.where(dataset.included)[0]
    if inc_idx.size == 0:
        raise ValueError("没有有效帧可供配准，请先检查提取设置或恢复有效帧")

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    # 1. Pick sharpest reference frame near temporal center for maximum drift overlap
    if len(inc_idx) >= 5:
        m_lo = len(inc_idx) // 5
        m_hi = max(m_lo + 1, len(inc_idx) - len(inc_idx) // 5)
        mid_sub = inc_idx[m_lo:m_hi]
        k_ref = int(mid_sub[int(np.argmax(dataset.lap_norm[mid_sub]))])
    else:
        k_ref = int(inc_idx[int(np.argmax(dataset.lap_norm[inc_idx]))])

    report(8, f"月面配准：选定第 #{k_ref + 1} 帧为参考帧，精确锁定全画幅漂移...")

    def _to_b2(arr: np.ndarray) -> np.ndarray:
        f = arr.astype(np.float64)
        eh, ew = (f.shape[0] // 2) * 2, (f.shape[1] // 2) * 2
        return 0.25 * (f[0:eh:2, 0:ew:2] + f[0:eh:2, 1:ew:2] + f[1:eh:2, 0:ew:2] + f[1:eh:2, 1:ew:2])

    ref_b2 = _to_b2(dataset.crops[k_ref])
    bh2, bw2 = ref_b2.shape
    shifts_xy = dataset.centroids.copy()
    dx_crop = np.zeros(n, dtype=np.float64)
    dy_crop = np.zeros(n, dtype=np.float64)
    alphas = np.ones(n, dtype=np.float64)

    ref_cx_c = dataset.centroids[k_ref, 0] - dataset.origins[k_ref, 0]
    ref_cy_c = dataset.centroids[k_ref, 1] - dataset.origins[k_ref, 1]

    for j, k in enumerate(inc_idx):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        if int(k) == k_ref:
            dx_crop[k] = 0.0
            dy_crop[k] = 0.0
            alphas[k] = 1.0
            shifts_xy[k, 0] = dataset.origins[k, 0] + cw / 2.0
            shifts_xy[k, 1] = dataset.origins[k, 1] + ch / 2.0
            continue

        dx_0 = (dataset.centroids[k, 0] - dataset.origins[k, 0]) - ref_cx_c
        dy_0 = (dataset.centroids[k, 1] - dataset.origins[k, 1]) - ref_cy_c
        ix = int(round(dx_0 / 2.0))
        iy = int(round(dy_0 / 2.0))

        # Mutual overlap rectangle in b2 coordinates:
        # mov(my, mx) aligns with ref(my - iy, mx - ix)
        rx0 = max(0, -ix)
        rx1 = min(bw2, bw2 - ix)
        ry0 = max(0, -iy)
        ry1 = min(bh2, bh2 - iy)
        mov_b2 = _to_b2(dataset.crops[k])

        if rx1 - rx0 >= 24 and ry1 - ry0 >= 24:
            ref_ov = ref_b2[ry0:ry1, rx0:rx1]
            mov_ov = mov_b2[ry0 + iy : ry1 + iy, rx0 + ix : rx1 + ix]
            rx_s, ry_s = _phase_corr_2d(ref_ov, mov_ov)
            dx_crop[k] = (ix + rx_s) * 2.0
            dy_crop[k] = (iy + ry_s) * 2.0
            m_ref = max(float(np.mean(ref_ov)), 1e-6)
            alphas[k] = float(np.clip(float(np.mean(mov_ov)) / m_ref, 0.35, 2.5))
        else:
            dx_crop[k] = dx_0
            dy_crop[k] = dy_0

        shifts_xy[k, 0] = dataset.origins[k, 0] + cw / 2.0 + dx_crop[k]
        shifts_xy[k, 1] = dataset.origins[k, 1] + ch / 2.0 + dy_crop[k]

    # Normalize alphas median to 1.0
    med_al = max(float(np.median(alphas[inc_idx])), 1e-3)
    alphas /= med_al

    # 2. Build crisp 1x Green/Mono reference surface from k_ref (avoids unaligned seeing blur in template)
    report(28, "准备 1× 参考月面图并分布 AP 控制点...")
    ref_1x = _extract_green_1x(dataset.crops[k_ref], is_color, bayer_pattern) / max(float(alphas[k_ref]), 1e-3)

    # 3. Auto AP grid sizing and placement
    min_dim = min(ch, cw)
    if ap_size <= 0:
        if min_dim <= 640:
            ap_sz = 64
        elif min_dim <= 1200:
            ap_sz = 96
        else:
            ap_sz = 128
    else:
        ap_sz = int(ap_size)
    ap_sz = max(32, min((ap_sz // 2) * 2, ((min_dim - 8) // 2) * 2))
    half = ap_sz // 2
    step = max(16, (ap_sz // 4) * 2)

    xs_ap = list(range(half, cw - half + 1, step))
    if not xs_ap or xs_ap[-1] < cw - half:
        xs_ap.append(cw - half)
    ys_ap = list(range(half, ch - half + 1, step))
    if not ys_ap or ys_ap[-1] < ch - half:
        ys_ap.append(ch - half)

    gy_ref = np.gradient(ref_1x, axis=0)
    gx_ref = np.gradient(ref_1x, axis=1)
    gmag_ref = np.hypot(gx_ref, gy_ref)

    ap_coords = []
    tex_scores = []
    for ay in ys_ap:
        for ax in xs_ap:
            patch_t = ref_1x[ay - half : ay + half, ax - half : ax + half]
            if float(np.max(patch_t)) <= 1e-12:
                continue
            g_sub = gmag_ref[ay - half + 2 : ay + half - 2, ax - half + 2 : ax + half - 2]
            ap_coords.append((float(ax), float(ay)))
            tex_scores.append(float(np.sqrt(np.mean(g_sub * g_sub))))

    if not ap_coords:
        ap_coords = [(cw / 2.0, ch / 2.0)]
        tex_scores = [1.0]

    ap_centers = np.array(ap_coords, dtype=np.float64)  # (M, 2)
    tex_arr = np.array(tex_scores, dtype=np.float64)
    pos_tex = tex_arr[tex_arr > 0.0]
    med_tex = float(np.median(pos_tex)) if pos_tex.size > 0 else 0.0
    has_texture = tex_arr >= max(0.15 * med_tex, 1e-9)
    if not np.any(has_texture):
        has_texture[int(np.argmax(tex_arr))] = True

    M = len(ap_centers)
    n_tex = int(np.sum(has_texture))
    report(36, f"布置 {M} 个 AP 区块 ({ap_sz}×{ap_sz} px，高纹理 {n_tex} 个)，评估各区域局部锐度...")

    # 4. Precompute per-frame Green/Mono maps and integral images for ultra-fast local AP sharpness
    # (ap_valid shape: (M, N))
    ap_shifts = np.zeros((M, n, 2), dtype=np.float64)
    ap_quality = np.zeros((M, n), dtype=np.float64)
    ap_valid = np.zeros((M, n), dtype=bool)

    kx_all = ap_centers[:, 0:1] + dx_crop[None, :]  # (M, N)
    ky_all = ap_centers[:, 1:2] + dy_crop[None, :]  # (M, N)
    for k in inc_idx:
        ap_valid[:, k] = (
            (kx_all[:, k] >= half + 4)
            & (kx_all[:, k] <= cw - half - 4)
            & (ky_all[:, k] >= half + 4)
            & (ky_all[:, k] <= ch - half - 4)
        )

    # Pre-cache 1x Green/Mono float32 planes for included frames if reasonable (< 500 MB), else compute on demand
    cache_limit_frames = max(1, int(500_000_000 // max(ch * cw * 4, 1)))
    use_cache = len(inc_idx) <= cache_limit_frames
    g1x_cache: dict[int, np.ndarray] = {}

    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        g1_sy, g1_sx = slices["G1"]
        g2_sy, g2_sx = slices["G2"]

    def _get_g1x(k_idx: int) -> np.ndarray:
        if k_idx in g1x_cache:
            return g1x_cache[k_idx]
        arr = _extract_green_1x(dataset.crops[k_idx], is_color, bayer_pattern)
        if use_cache:
            g1x_cache[k_idx] = arr.astype(np.float32)
        return arr

    # Integral image per frame k for O(1) local AP sharpness across all M APs
    for idx_j, k in enumerate(inc_idx):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        g1x = _get_g1x(int(k)).astype(np.float64)
        # Bayer-safe gradient energy at 2x subgrid (or full grid gradient for Mono)
        if is_color:
            g1 = g1x[g1_sy::2, g1_sx::2]
            g2 = g1x[g2_sy::2, g2_sx::2]
            gh, gw = min(g1.shape[0], g2.shape[0]), min(g1.shape[1], g2.shape[1])
            g1, g2 = g1[:gh, :gw], g2[:gh, :gw]
            if slices["G1"] == (0, 1):
                diff = (g1[:-1, :-1] - g2[:-1, 1:]) ** 2 + (g1[1:, :-1] - g2[:-1, :-1]) ** 2 + (g1[:-1, :-1] - g2[:-1, :-1]) ** 2
            else:
                diff = (g1[:-1, 1:] - g2[:-1, :-1]) ** 2 + (g1[1:, :-1] - g2[:-1, :-1]) ** 2 + (g1[:-1, :-1] - g2[:-1, :-1]) ** 2
            lum_e = np.pad(diff, ((0, 1), (0, 1)), mode="edge")
            lum_s = g1 + g2
            sat_e = np.zeros((gh + 1, gw + 1), dtype=np.float64)
            sat_s = np.zeros((gh + 1, gw + 1), dtype=np.float64)
            sat_e[1:, 1:] = np.cumsum(np.cumsum(lum_e, axis=0), axis=1)
            sat_s[1:, 1:] = np.cumsum(np.cumsum(lum_s, axis=0), axis=1)
            vis_m = np.where(ap_valid[:, k])[0]
            if vis_m.size > 0:
                y0_2 = np.clip((np.rint(ky_all[vis_m, k] - half).astype(np.int32)) // 2, 0, gh - 2)
                x0_2 = np.clip((np.rint(kx_all[vis_m, k] - half).astype(np.int32)) // 2, 0, gw - 2)
                h2 = max(4, ap_sz // 2)
                y1_2 = np.clip(y0_2 + h2, y0_2 + 2, gh)
                x1_2 = np.clip(x0_2 + h2, x0_2 + 2, gw)
                e_sum = sat_e[y1_2, x1_2] - sat_e[y0_2, x1_2] - sat_e[y1_2, x0_2] + sat_e[y0_2, x0_2]
                s_sum = sat_s[y1_2, x1_2] - sat_s[y0_2, x1_2] - sat_s[y1_2, x0_2] + sat_s[y0_2, x0_2]
                ap_quality[vis_m, k] = np.sqrt(np.maximum(e_sum, 0.0)) / np.maximum(s_sum, 1e-6 * dataset.raw_max) * 1e3
        else:
            gx_k = g1x[:, 2:] - g1x[:, :-2]
            gy_k = g1x[2:, :] - g1x[:-2, :]
            e_map = np.zeros((ch, cw), dtype=np.float64)
            e_map[1:-1, 1:-1] = gx_k[1:-1, :] ** 2 + gy_k[:, 1:-1] ** 2
            sat_e = np.zeros((ch + 1, cw + 1), dtype=np.float64)
            sat_s = np.zeros((ch + 1, cw + 1), dtype=np.float64)
            sat_e[1:, 1:] = np.cumsum(np.cumsum(e_map, axis=0), axis=1)
            sat_s[1:, 1:] = np.cumsum(np.cumsum(np.maximum(g1x, 0.0), axis=0), axis=1)
            vis_m = np.where(ap_valid[:, k])[0]
            if vis_m.size > 0:
                y0_1 = np.clip(np.rint(ky_all[vis_m, k] - half).astype(np.int32), 0, ch - ap_sz)
                x0_1 = np.clip(np.rint(kx_all[vis_m, k] - half).astype(np.int32), 0, cw - ap_sz)
                y1_1 = y0_1 + ap_sz
                x1_1 = x0_1 + ap_sz
                e_sum = sat_e[y1_1, x1_1] - sat_e[y0_1, x1_1] - sat_e[y1_1, x0_1] + sat_e[y0_1, x0_1]
                s_sum = sat_s[y1_1, x1_1] - sat_s[y0_1, x1_1] - sat_s[y1_1, x0_1] + sat_s[y0_1, x0_1]
                ap_quality[vis_m, k] = np.sqrt(np.maximum(e_sum, 0.0)) / np.maximum(s_sum, 1e-6 * dataset.raw_max) * 1e3

    # 5. Per-AP batched local Gauss-Newton seeing alignment for textured APs
    report(52, f"逐块执行局部视宁度畸变拟合 ({n_tex} 个纹理 AP)...")
    yy_ap, xx_ap = np.mgrid[0:ap_sz, 0:ap_sz].astype(np.float64)
    w_ap = np.outer(np.hanning(ap_sz), np.hanning(ap_sz))
    # Crop inner 4px border to guarantee safe sampling
    w_ap[:3, :] = 0.0
    w_ap[-3:, :] = 0.0
    w_ap[:, :3] = 0.0
    w_ap[:, -3:] = 0.0
    w_flat = w_ap.ravel()

    tex_indices = np.where(has_texture)[0]
    for tj, m in enumerate(tex_indices):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        vis_k = np.where(ap_valid[m])[0]
        if vis_k.size < 2:
            continue

        ax, ay = float(ap_centers[m, 0]), float(ap_centers[m, 1])
        ax0, ay0 = int(round(ax - half)), int(round(ay - half))
        T = ref_1x[ay0 : ay0 + ap_sz, ax0 : ax0 + ap_sz]
        gTy = gy_ref[ay0 : ay0 + ap_sz, ax0 : ax0 + ap_sz]
        gTx = gx_ref[ay0 : ay0 + ap_sz, ax0 : ax0 + ap_sz]

        V = len(vis_k)
        # Integer origin (even-aligned) + fractional initial alignment offset inside ap_sz patch
        px0 = np.clip((np.rint(kx_all[m, vis_k] - half).astype(np.int32) // 2) * 2, 0, cw - ap_sz)
        py0 = np.clip((np.rint(ky_all[m, vis_k] - half).astype(np.int32) // 2) * 2, 0, ch - ap_sz)
        sub_x0 = (kx_all[m, vis_k] - half) - px0  # initial global fractional offset
        sub_y0 = (ky_all[m, vis_k] - half) - py0

        # Extract normalized 1x Green/Mono patches (V, ap_sz, ap_sz)
        obs = np.empty((V, ap_sz, ap_sz), dtype=np.float64)
        for vi, k_idx in enumerate(vis_k):
            g1x = _get_g1x(int(k_idx)).astype(np.float64)
            obs[vi] = g1x[py0[vi] : py0[vi] + ap_sz, px0[vi] : px0[vi] + ap_sz] / max(float(alphas[k_idx]), 1e-3)

        # Coarse-to-fine Gauss-Newton [dx_loc, dy_loc, dbias]:
        # Stage 1: 2x2-binned coarse alignment (wide ~4 px capture radius)
        dx_loc = np.zeros(V, dtype=np.float64)
        dy_loc = np.zeros(V, dtype=np.float64)

        T_c = 0.25 * (T[0::2, 0::2] + T[0::2, 1::2] + T[1::2, 0::2] + T[1::2, 1::2])
        obs_c = 0.25 * (obs[:, 0::2, 0::2] + obs[:, 0::2, 1::2] + obs[:, 1::2, 0::2] + obs[:, 1::2, 1::2])
        gTy_c, gTx_c = np.gradient(T_c)
        ap_c = ap_sz // 2
        yy_c, xx_c = np.mgrid[0:ap_c, 0:ap_c].astype(np.float64)
        w_c = np.outer(np.hanning(ap_c), np.hanning(ap_c))
        w_c[:2, :] = 0.0
        w_c[-2:, :] = 0.0
        w_c[:, :2] = 0.0
        w_c[:, -2:] = 0.0
        wc_flat = w_c.ravel()
        dx_c = np.zeros(V, dtype=np.float64)
        dy_c = np.zeros(V, dtype=np.float64)
        db_c = np.zeros(V, dtype=np.float64)
        sub_xc = sub_x0 * 0.5
        sub_yc = sub_y0 * 0.5
        sum_wc = float(np.sum(wc_flat))

        for _ in range(3):
            xr_c = np.clip(xx_c[None, :, :] - sub_xc[:, None, None] - dx_c[:, None, None], 0.0, ap_c - 1.001)
            yr_c = np.clip(yy_c[None, :, :] - sub_yc[:, None, None] - dy_c[:, None, None], 0.0, ap_c - 1.001)
            y0_c = np.floor(yr_c).astype(np.int32)
            x0_c = np.floor(xr_c).astype(np.int32)
            wy_c = yr_c - y0_c
            wx_c = xr_c - x0_c

            def _samp_c(img2d: np.ndarray) -> np.ndarray:
                return (
                    (1.0 - wy_c) * (1.0 - wx_c) * img2d[y0_c, x0_c]
                    + (1.0 - wy_c) * wx_c * img2d[y0_c, x0_c + 1]
                    + wy_c * (1.0 - wx_c) * img2d[y0_c + 1, x0_c]
                    + wy_c * wx_c * img2d[y0_c + 1, x0_c + 1]
                )

            pred_c = _samp_c(T_c)
            dp_dx_c = -_samp_c(gTx_c)
            dp_dy_c = -_samp_c(gTy_c)
            res_c = obs_c - pred_c - db_c[:, None, None]
            J0_c = dp_dx_c.reshape(V, -1)
            J1_c = dp_dy_c.reshape(V, -1)
            rf_c = res_c.reshape(V, -1)
            wJ0_c = wc_flat[None, :] * J0_c
            wJ1_c = wc_flat[None, :] * J1_c
            A_c = np.zeros((V, 3, 3), dtype=np.float64)
            A_c[:, 0, 0] = np.sum(wJ0_c * J0_c, axis=1) + 1e-6
            A_c[:, 0, 1] = A_c[:, 1, 0] = np.sum(wJ0_c * J1_c, axis=1)
            A_c[:, 0, 2] = A_c[:, 2, 0] = np.sum(wJ0_c, axis=1)
            A_c[:, 1, 1] = np.sum(wJ1_c * J1_c, axis=1) + 1e-6
            A_c[:, 1, 2] = A_c[:, 2, 1] = np.sum(wJ1_c, axis=1)
            A_c[:, 2, 2] = sum_wc + 1e-6
            bv_c = np.stack([np.sum(wJ0_c * rf_c, axis=1), np.sum(wJ1_c * rf_c, axis=1), np.sum(wc_flat[None, :] * rf_c, axis=1)], axis=1)
            del_c = np.linalg.solve(A_c, bv_c[:, :, None])[:, :, 0]
            ddxc = np.clip(del_c[:, 0], -0.8, 0.8)
            ddyc = np.clip(del_c[:, 1], -0.8, 0.8)
            dx_c = np.clip(dx_c + ddxc, -2.0, 2.0)
            dy_c = np.clip(dy_c + ddyc, -2.0, 2.0)
            db_c += del_c[:, 2]
            if max(float(np.max(np.abs(ddxc))), float(np.max(np.abs(ddyc)))) < 5e-3:
                break

        dx_loc = dx_c * 2.0
        dy_loc = dy_c * 2.0
        dbias = db_c

        # Stage 2: Full 1x subpixel refinement
        for _ in range(4):
            xr = np.clip(xx_ap[None, :, :] - sub_x0[:, None, None] - dx_loc[:, None, None], 0.0, ap_sz - 1.001)
            yr = np.clip(yy_ap[None, :, :] - sub_y0[:, None, None] - dy_loc[:, None, None], 0.0, ap_sz - 1.001)

            y0_r = np.floor(yr).astype(np.int32)
            x0_r = np.floor(xr).astype(np.int32)
            wy_r = yr - y0_r
            wx_r = xr - x0_r

            def _samp(img2d: np.ndarray) -> np.ndarray:
                return (
                    (1.0 - wy_r) * (1.0 - wx_r) * img2d[y0_r, x0_r]
                    + (1.0 - wy_r) * wx_r * img2d[y0_r, x0_r + 1]
                    + wy_r * (1.0 - wx_r) * img2d[y0_r + 1, x0_r]
                    + wy_r * wx_r * img2d[y0_r + 1, x0_r + 1]
                )

            pred = _samp(T)
            dp_dx = -_samp(gTx)
            dp_dy = -_samp(gTy)

            res = obs - pred - dbias[:, None, None]
            J0 = dp_dx.reshape(V, -1)
            J1 = dp_dy.reshape(V, -1)
            rf = res.reshape(V, -1)

            wJ0 = w_flat[None, :] * J0
            wJ1 = w_flat[None, :] * J1
            sum_w = float(np.sum(w_flat))

            A = np.zeros((V, 3, 3), dtype=np.float64)
            A[:, 0, 0] = np.sum(wJ0 * J0, axis=1) + 1e-6
            A[:, 0, 1] = A[:, 1, 0] = np.sum(wJ0 * J1, axis=1)
            A[:, 0, 2] = A[:, 2, 0] = np.sum(wJ0, axis=1)
            A[:, 1, 1] = np.sum(wJ1 * J1, axis=1) + 1e-6
            A[:, 1, 2] = A[:, 2, 1] = np.sum(wJ1, axis=1)
            A[:, 2, 2] = sum_w + 1e-6

            bv = np.stack([np.sum(wJ0 * rf, axis=1), np.sum(wJ1 * rf, axis=1), np.sum(w_flat[None, :] * rf, axis=1)], axis=1)
            delta = np.linalg.solve(A, bv[:, :, None])[:, :, 0]
            ddx = np.clip(delta[:, 0], -0.9, 0.9)
            ddy = np.clip(delta[:, 1], -0.9, 0.9)
            dx_loc = np.clip(dx_loc + ddx, -4.0, 4.0)
            dy_loc = np.clip(dy_loc + ddy, -4.0, 4.0)
            dbias += delta[:, 2]
            if max(float(np.max(np.abs(ddx))), float(np.max(np.abs(ddy)))) < 2e-3:
                break

        # Validate correlation against template (reject wild mismatches)
        obs_f = obs.reshape(V, -1)
        xr = np.clip(xx_ap[None, :, :] - sub_x0[:, None, None] - dx_loc[:, None, None], 0.0, ap_sz - 1.001)
        yr = np.clip(yy_ap[None, :, :] - sub_y0[:, None, None] - dy_loc[:, None, None], 0.0, ap_sz - 1.001)
        y0_r = np.floor(yr).astype(np.int32)
        x0_r = np.floor(xr).astype(np.int32)
        wy_r = yr - y0_r
        wx_r = xr - x0_r
        pred_fin = (
            (1.0 - wy_r) * (1.0 - wx_r) * T[y0_r, x0_r]
            + (1.0 - wy_r) * wx_r * T[y0_r, x0_r + 1]
            + wy_r * (1.0 - wx_r) * T[y0_r + 1, x0_r]
            + wy_r * wx_r * T[y0_r + 1, x0_r + 1]
        ).reshape(V, -1)
        w_sum = max(float(np.sum(w_flat)), 1e-9)
        o_m = np.sum(w_flat[None, :] * obs_f, axis=1, keepdims=True) / w_sum
        p_m = np.sum(w_flat[None, :] * pred_fin, axis=1, keepdims=True) / w_sum
        do = obs_f - o_m
        dp = pred_fin - p_m
        corr = np.sum(w_flat[None, :] * do * dp, axis=1) / np.sqrt(
            np.maximum(np.sum(w_flat[None, :] * do * do, axis=1), 1e-12)
            * np.maximum(np.sum(w_flat[None, :] * dp * dp, axis=1), 1e-12)
        )
        good = (corr >= 0.50) & (np.hypot(dx_loc, dy_loc) <= 3.9)
        dx_loc = np.where(good, dx_loc, 0.0)
        dy_loc = np.where(good, dy_loc, 0.0)

        # Keep mean AP distortion zeroed across valid frames so global lunar geometry remains rigid
        if np.any(good):
            dx_loc -= float(np.mean(dx_loc[good]))
            dy_loc -= float(np.mean(dy_loc[good]))

        ap_shifts[m, vis_k, 0] = dx_loc
        ap_shifts[m, vis_k, 1] = dy_loc

        if (tj + 1) % max(1, n_tex // 10) == 0 or (tj + 1) == n_tex:
            report(52 + int(36 * (tj + 1) / max(n_tex, 1)), f"月面 AP 局部对齐 {tj + 1} / {n_tex}...")

    # 6. Interpolate local shifts for smooth / untextured APs from 4 nearest textured APs
    untex_indices = np.where(~has_texture)[0]
    if untex_indices.size > 0 and tex_indices.size > 0:
        for m in untex_indices:
            d2 = np.sum((ap_centers[tex_indices] - ap_centers[m : m + 1]) ** 2, axis=1)
            k_nn = min(4, len(tex_indices))
            nn_pos = np.argpartition(d2, k_nn - 1)[:k_nn]
            nn_aps = tex_indices[nn_pos]
            wt = 1.0 / (d2[nn_pos] + (0.5 * ap_sz) ** 2)
            wt /= np.sum(wt)
            ap_shifts[m] = np.tensordot(wt, ap_shifts[nn_aps], axes=(0, 0))

    # 7. Global frame quality score & nRMSE summary from per-AP metrics
    q_sharp = np.zeros(n, dtype=np.float64)
    nrmse = np.zeros(n, dtype=np.float64)
    ap_z = np.zeros((M, n), dtype=np.float64)
    for m in range(M):
        vis = ap_valid[m]
        if np.sum(vis) >= 3:
            sub_q = ap_quality[m, vis]
            iqr = float(np.percentile(sub_q, 75) - np.percentile(sub_q, 25))
            sc_v = iqr if iqr > 1e-9 else max(float(np.std(sub_q)), 1e-9)
            ap_z[m, vis] = (sub_q - float(np.median(sub_q))) / sc_v

    for k in inc_idx:
        vis_k = ap_valid[:, k]
        if np.any(vis_k):
            q_sharp[k] = float(np.mean(ap_quality[vis_k, k]))
            nrmse[k] = float(np.median(np.hypot(ap_shifts[vis_k, k, 0], ap_shifts[vis_k, k, 1])))

    def robust_z(arr: np.ndarray) -> np.ndarray:
        sub = arr[inc_idx]
        iqr = float(np.percentile(sub, 75) - np.percentile(sub, 25))
        scale_v = iqr if iqr > 1e-9 else max(float(np.std(sub)), 1e-9)
        return (arr - float(np.median(sub))) / scale_v

    per_frame_ap_z = np.zeros(n, dtype=np.float64)
    for k in inc_idx:
        vis_k = ap_valid[:, k]
        if np.any(vis_k):
            per_frame_ap_z[k] = float(np.mean(ap_z[vis_k, k]))

    quality_score = 0.65 * per_frame_ap_z + 0.35 * robust_z(dataset.lap_norm)

    # 8. Measure atmospheric RGB dispersion on top textured AP(s) if color
    rgb_offsets = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    if is_color and tex_indices.size > 0:
        best_m = int(tex_indices[int(np.argmax(tex_arr[tex_indices]))])
        ax, ay = int(round(ap_centers[best_m, 0])), int(round(ap_centers[best_m, 1]))
        deb = quick_debayer(dataset.crops[k_ref], bayer_pattern)
        p_deb = deb[ay - half : ay + half, ax - half : ax + half]
        if p_deb.shape[0] >= 32 and p_deb.shape[1] >= 32:
            dy_rg, dx_rg = _fft_shift_2d(p_deb[:, :, 1], p_deb[:, :, 0])
            dy_bg, dx_bg = _fft_shift_2d(p_deb[:, :, 1], p_deb[:, :, 2])
            # Convert 1x offset to 2x convention
            rgb_offsets[0] = (float(np.clip(dx_rg * 2.0, -4.0, 4.0)), float(np.clip(dy_rg * 2.0, -4.0, 4.0)))
            rgb_offsets[2] = (float(np.clip(dx_bg * 2.0, -4.0, 4.0)), float(np.clip(dy_bg * 2.0, -4.0, 4.0)))

    lunar_data = LunarAPData(
        ap_centers=ap_centers,
        ap_size=int(ap_sz),
        ap_shifts=ap_shifts,
        ap_quality=ap_quality,
        ap_valid=ap_valid,
        ref_frame_idx=int(k_ref),
        has_texture=has_texture,
    )
    ref_out = ref_1x[:, :, None] if not is_color else np.repeat(ref_1x[:, :, None], 3, axis=2)
    report(98, f"月面多点 AP 配准完成 ({M} 个 AP，高质量纹理 {n_tex} 个)")
    return AlignmentResult(
        shifts_xy=shifts_xy,
        alphas=alphas,
        q_sharp=q_sharp,
        nrmse=nrmse,
        quality_score=quality_score,
        rgb_offsets_2x=rgb_offsets,
        reference_model=ref_out,
        lunar_ap=lunar_data,
    )


def _align_compact_roi(
    dataset: ExtractedDataset,
    is_color: bool,
    bayer_pattern: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> AlignmentResult:
    """Extract centered square local ROI around centroids so native full-frame planet/transit aligns rapidly."""
    ch, cw = dataset.crop_h, dataset.crop_w
    roi_sz = max(32, min(224, (min(ch, cw) // 2) * 2))
    half = roi_sz // 2
    n = len(dataset.crops)
    roi_crops = np.empty((n, roi_sz, roi_sz), dtype=dataset.crops.dtype)
    roi_origins = np.empty((n, 2), dtype=np.int32)
    roi_masks = np.ones((n, roi_sz, roi_sz), dtype=bool) if dataset.static_masks is not None else None

    for k in range(n):
        cx_l = dataset.centroids[k, 0] - dataset.origins[k, 0]
        cy_l = dataset.centroids[k, 1] - dataset.origins[k, 1]
        rx0 = int(round((cx_l - half) / 2.0)) * 2
        ry0 = int(round((cy_l - half) / 2.0)) * 2
        rx0 = max(0, min(((cw - roi_sz) // 2) * 2, rx0))
        ry0 = max(0, min(((ch - roi_sz) // 2) * 2, ry0))
        roi_crops[k] = dataset.crops[k, ry0 : ry0 + roi_sz, rx0 : rx0 + roi_sz]
        roi_origins[k, 0] = dataset.origins[k, 0] + rx0
        roi_origins[k, 1] = dataset.origins[k, 1] + ry0
        if roi_masks is not None and dataset.static_masks is not None:
            roi_masks[k] = dataset.static_masks[k, ry0 : ry0 + roi_sz, rx0 : rx0 + roi_sz]

    roi_ds = ExtractedDataset(
        source_path=dataset.source_path,
        mode=dataset.mode,
        is_color=dataset.is_color,
        bayer_pattern=dataset.bayer_pattern,
        crop_size=roi_sz,
        raw_max=dataset.raw_max,
        frame_names=dataset.frame_names,
        crops=roi_crops,
        origins=roi_origins,
        centroids=dataset.centroids,
        timestamps_sec=dataset.timestamps_sec,
        fluxes=dataset.fluxes,
        peaks=dataset.peaks,
        sharp_raw=dataset.sharp_raw,
        sharp_norm=dataset.sharp_norm,
        lap_norm=dataset.lap_norm,
        included=dataset.included,
        exclude_reasons=dataset.exclude_reasons,
        bg_vals=dataset.bg_vals,
        static_masks=roi_masks,
        static_centers=dataset.static_centers,
        sensor_width=dataset.sensor_width,
        sensor_height=dataset.sensor_height,
        crop_h=roi_sz,
        crop_w=roi_sz,
    )
    return align_and_score(roi_ds, is_color, bayer_pattern, progress_cb=progress_cb, cancel_flag=cancel_flag)


def align_and_score(
    dataset: ExtractedDataset,
    is_color: bool,
    bayer_pattern: str,
    ap_size: int = 0,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> AlignmentResult:
    """Run iterative Bayer-exact/Mono subpixel alignment, quality scoring, and RGB dispersion measurement."""
    n = len(dataset.crops)
    inc_idx = np.where(dataset.included)[0]
    if inc_idx.size == 0:
        raise ValueError("没有有效帧可供配准，请先检查提取设置或恢复有效帧")

    if dataset.mode == "lunar":
        return _align_lunar_surface(
            dataset, is_color, bayer_pattern, ap_size=ap_size, progress_cb=progress_cb, cancel_flag=cancel_flag
        )

    if dataset.crop_h != dataset.crop_w or max(dataset.crop_h, dataset.crop_w) > 256:
        return _align_compact_roi(
            dataset, is_color, bayer_pattern, progress_cb=progress_cb, cancel_flag=cancel_flag
        )

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    shifts_xy = dataset.centroids.copy()
    med_fl = max(float(np.median(dataset.fluxes[inc_idx])), 1.0)
    alphas = np.clip(dataset.fluxes / med_fl, 0.25, 3.0)

    if dataset.mode == "planet" and dataset.crop_size >= 96:
        box_s_est = min(dataset.crop_size - 8, 192, max(56, ((dataset.crop_size // 2) // 2) * 2))
        out_size = min(512, max(160, ((box_s_est * 2 + 32) // 16) * 16))
    else:
        out_size = min(512, max(160, ((dataset.crop_size * 2 + 32) // 16) * 16))
    # For large datasets, use representative uniform subset to build the model cleanly & fast
    n_model = min(len(inc_idx), 1500)
    model_sub_early = inc_idx[np.linspace(0, len(inc_idx) - 1, min(len(inc_idx), 700), dtype=int)]
    model_sub_late = inc_idx[np.linspace(0, len(inc_idx) - 1, n_model, dtype=int)]

    thresh_c = max(0.015 * dataset.raw_max, 4.0)
    yy_o, xx_o = np.mgrid[0:out_size, 0:out_size]

    n_passes = 4
    for it in range(n_passes):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        use_idx = model_sub_early if it < 2 else model_sub_late
        pf = 0.85 if it < 2 else 0.72
        model = _quick_drizzle_model(dataset, shifts_xy, alphas, use_idx, is_color, bayer_pattern, out_size, pixfrac=pf)

        # Re-center target in model canvas
        lum = model.mean(axis=-1)
        mc = lum > thresh_c
        if np.any(mc):
            cy_o = float((lum[mc] * yy_o[mc]).sum() / lum[mc].sum())
            cx_o = float((lum[mc] * xx_o[mc]).sum() / lum[mc].sum())
            dx_rec = (cx_o - out_size / 2.0) / 2.0
            dy_rec = (cy_o - out_size / 2.0) / 2.0
            shifts_xy[inc_idx, 0] += dx_rec
            shifts_xy[inc_idx, 1] += dy_rec

        shifts_xy, alphas, max_move = _refine_shifts_batch(
            dataset, shifts_xy, alphas, model, is_color, bayer_pattern, out_size, inc_idx
        )
        med_al = max(float(np.median(alphas[inc_idx])), 1e-3)
        alphas /= med_al
        pct = 10 + int(65 * (it + 1) / n_passes)
        report(pct, f"亚像素迭代配准第 {it + 1}/{n_passes} 轮：最大更新 {max_move:.4f} px")
        if max_move < 0.012 and it >= 2:
            break

    if cancel_flag and cancel_flag():
        raise InterruptedError("已取消")

    report(80, "构建高精度参考模型并计算无噪偏锐度评分...")
    ref_model = _quick_drizzle_model(dataset, shifts_xy, alphas, model_sub_late, is_color, bayer_pattern, out_size, pixfrac=0.70)

    q_sharp, nrmse = _compute_matched_filter_quality(
        dataset, shifts_xy, alphas, ref_model, is_color, bayer_pattern, out_size
    )

    # Compute combined robust quality score over included frames
    def robust_z(arr: np.ndarray) -> np.ndarray:
        sub = arr[inc_idx]
        iqr = float(np.percentile(sub, 75) - np.percentile(sub, 25))
        scale_v = iqr if iqr > 1e-9 else max(float(np.std(sub)), 1e-9)
        return (arr - float(np.median(sub))) / scale_v

    quality_score = 0.6 * robust_z(q_sharp) + 0.4 * robust_z(dataset.lap_norm) - 0.35 * robust_z(nrmse)

    # Measure atmospheric RGB dispersion in 2x output pixels
    rgb_offsets = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    if is_color:
        c0 = max(0, out_size // 2 - 56)
        c1 = min(out_size, out_size // 2 + 56)
        dy_rg, dx_rg = _fft_shift_2d(ref_model[c0:c1, c0:c1, 1], ref_model[c0:c1, c0:c1, 0])
        dy_bg, dx_bg = _fft_shift_2d(ref_model[c0:c1, c0:c1, 1], ref_model[c0:c1, c0:c1, 2])
        # Clamp wild dispersion estimates if target has very low blue/red SNR
        rgb_offsets[0] = (float(np.clip(dx_rg, -4.0, 4.0)), float(np.clip(dy_rg, -4.0, 4.0)))
        rgb_offsets[2] = (float(np.clip(dx_bg, -4.0, 4.0)), float(np.clip(dy_bg, -4.0, 4.0)))

    report(98, "配准与质量分析完成")
    return AlignmentResult(
        shifts_xy=shifts_xy,
        alphas=alphas,
        q_sharp=q_sharp,
        nrmse=nrmse,
        quality_score=quality_score,
        rgb_offsets_2x=rgb_offsets,
        reference_model=ref_model,
    )
