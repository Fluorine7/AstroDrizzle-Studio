"""Vectorized subpixel registration (Bayer-exact or Mono), matched-filter quality scoring, and RGB dispersion."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .extractor import ExtractedDataset
from .io_formats import bayer_channel_slices, bayer_masks

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class AlignmentResult:
    shifts_xy: np.ndarray        # (N, 2) global top-down subpixel centers (cx, cy)
    alphas: np.ndarray           # (N,) normalized photometric flux scale factors
    q_sharp: np.ndarray          # (N,) noise-unbiased matched-filter optical sharpness
    nrmse: np.ndarray            # (N,) normalized model residual error
    quality_score: np.ndarray    # (N,) combined ranking score (higher = sharper/cleaner)
    rgb_offsets_2x: dict         # {0: (dx_r, dy_r), 1: (0, 0), 2: (dx_b, dy_b)} in 2x output pixels
    reference_model: np.ndarray  # (M, M, 3) or (M, M, 1)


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
    cs = dataset.crop_size
    n_ch = 3 if is_color else 1

    num = np.zeros((out_size, out_size, n_ch), dtype=np.float64)
    den = np.zeros((out_size, out_size, n_ch), dtype=np.float64)

    ys_loc = np.arange(cs, dtype=np.float64)
    xs_loc = np.arange(cs, dtype=np.float64)
    Y_grid = np.arange(out_size, dtype=np.float64)[None, :]
    X_grid = np.arange(out_size, dtype=np.float64)[None, :]

    if is_color:
        r_m, g_m, b_m = bayer_masks(cs, cs, bayer_pattern)
        ch_masks_f = [r_m.astype(np.float64), g_m.astype(np.float64), b_m.astype(np.float64)]
    else:
        ch_masks_f = [np.ones((cs, cs), dtype=np.float64)]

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
    cs = dataset.crop_size
    n_ch = 3 if is_color else 1

    grad_y = np.zeros_like(model)
    grad_x = np.zeros_like(model)
    for c in range(n_ch):
        grad_y[:, :, c] = np.gradient(model[:, :, c], axis=0)
        grad_x[:, :, c] = np.gradient(model[:, :, c], axis=1)

    # Use full inner box in transit mode (since edge frames may have clamped crop origin);
    # use fast central box in planet mode.
    if dataset.mode == "planet" and cs >= 96:
        box_s = min(cs - 8, 192, max(56, ((cs // 2) // 2) * 2))
        b0 = ((cs - box_s) // 4) * 2  # guaranteed even
        b1 = b0 + box_s
    else:
        b0 = 4
        b1 = cs - 4

    bh = b1 - b0
    yy, xx = np.mgrid[b0:b1, b0:b1]
    if is_color:
        r_m, g_m, b_m = bayer_masks(bh, bh, bayer_pattern)
        ch_bools = [r_m, g_m, b_m]
    else:
        ch_bools = [np.ones((bh, bh), dtype=bool)]

    new_shifts = shifts_xy.copy()
    new_alphas = alphas.copy()
    max_move = 0.0

    for s0 in range(0, len(target_indices), batch_size):
        b_idx = target_indices[s0 : s0 + batch_size]
        M = len(b_idx)
        obs = subtract_bg_batch(dataset.crops[b_idx, b0:b1, b0:b1], dataset.bg_vals[b_idx], is_color, bayer_pattern)
        if dataset.static_masks is not None:
            valid = dataset.static_masks[b_idx, b0:b1, b0:b1]
        else:
            valid = np.ones((M, bh, bh), dtype=bool)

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
    cs = dataset.crop_size
    n_ch = 3 if is_color else 1
    hp_model = model - _gaussian_blur_3d(model, sigma=2.2)

    if dataset.mode == "planet" and cs >= 96:
        box_s = min(cs - 8, 192, max(56, ((cs // 2) // 2) * 2))
        b0 = ((cs - box_s) // 4) * 2
        b1 = b0 + box_s
    else:
        b0 = 4
        b1 = cs - 4

    bh = b1 - b0
    yy, xx = np.mgrid[b0:b1, b0:b1]
    if is_color:
        r_m, g_m, b_m = bayer_masks(bh, bh, bayer_pattern)
        ch_bools = [r_m, g_m, b_m]
    else:
        ch_bools = [np.ones((bh, bh), dtype=bool)]

    q_sharp = np.empty(n, dtype=np.float64)
    nrmse = np.empty(n, dtype=np.float64)
    sig_thresh = max(0.015 * dataset.raw_max, 4.0)

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        M = s1 - s0
        obs = subtract_bg_batch(dataset.crops[s0:s1, b0:b1, b0:b1], dataset.bg_vals[s0:s1], is_color, bayer_pattern)
        valid = dataset.static_masks[s0:s1, b0:b1, b0:b1] if dataset.static_masks is not None else np.ones((M, bh, bh), dtype=bool)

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


def align_and_score(
    dataset: ExtractedDataset,
    is_color: bool,
    bayer_pattern: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> AlignmentResult:
    """Run iterative Bayer-exact/Mono subpixel alignment, quality scoring, and RGB dispersion measurement."""
    n = len(dataset.crops)
    inc_idx = np.where(dataset.included)[0]
    if inc_idx.size == 0:
        raise ValueError("没有有效帧可供配准，请先检查提取设置或恢复有效帧")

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
