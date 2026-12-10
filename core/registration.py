"""Vectorized subpixel registration (Bayer-exact or Mono), matched-filter quality scoring, and RGB dispersion."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import zip_longest
from typing import Callable, Optional, Tuple

import numpy as np

from .chromatic import estimate_bayer_chromatic_alignment
from .extractor import ExtractedDataset, _dilate_mask, _phase_corr_2d, _prepare_phase_correlation
from .io_formats import bayer_channel_slices, bayer_masks
from .sky import border_connected

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class LunarAPData:
    ap_centers: np.ndarray       # (M, 2) (ax, ay) in reference crop coordinates
    ap_size: int                 # even raw AP patch size
    ap_shifts: np.ndarray        # (M, N, 2) local subpixel warp (dx, dy) in raw px relative to global shift
    ap_quality: np.ndarray       # (M, N) per-AP Bayer-safe local sharpness
    ap_valid: np.ndarray         # (M, N) bool AP has sensor overlap, including partial edge patches
    ref_frame_idx: int
    has_texture: np.ndarray      # (M,) bool
    is_sky: Optional[np.ndarray] = None  # (M,) dark patches consistent with the sky around the sensor border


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
    rgb_scales: tuple[float, float, float] = (1.0, 1.0, 1.0)
    aligned_frames: Optional[np.ndarray] = None

    def covers_frames(self, indices: np.ndarray) -> bool:
        return self.aligned_frames is None or bool(np.all(self.aligned_frames[indices]))


def _minimum_signal(raw_max: float) -> float:
    return max(0.015 * raw_max, 4.0 * min(1.0, raw_max / 255.0))


def _compact_alignment_box(dataset: ExtractedDataset) -> tuple[int, int, int, int]:
    height, width = dataset.crop_h, dataset.crop_w
    if dataset.mode == "planet" and height == width and height >= 96:
        size = min(height - 8, 192, max(56, (height // 4) * 2))
        start = ((height - size) // 4) * 2
        return start, start + size, start, start + size
    dy = min(4, ((height - 2) // 4) * 2)
    dx = min(4, ((width - 2) // 4) * 2)
    return dy, height - dy, dx, width - dx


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
    ch, cw = dataset.crop_h, dataset.crop_w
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
    n_ch = 3 if is_color else 1

    grad_y = np.zeros_like(model)
    grad_x = np.zeros_like(model)
    for c in range(n_ch):
        grad_y[:, :, c] = np.gradient(model[:, :, c], axis=0)
        grad_x[:, :, c] = np.gradient(model[:, :, c], axis=1)

    by0, by1, bx0, bx1 = _compact_alignment_box(dataset)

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
    n_ch = 3 if is_color else 1
    hp_model = model - _gaussian_blur_3d(model, sigma=2.2)

    by0, by1, bx0, bx1 = _compact_alignment_box(dataset)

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
    sig_thresh = _minimum_signal(dataset.raw_max)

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


def _interpolate_bayer_green(image: np.ndarray, sites: dict[str, tuple[int, int]]) -> None:
    """Replace only the R/B sites in an owned float32 plane or stack."""
    padded = np.pad(image, ((0, 0),) * (image.ndim - 2) + ((1, 1), (1, 1)), mode="edge")
    interpolated = padded[..., :-2, 1:-1] + padded[..., 2:, 1:-1]
    interpolated += padded[..., 1:-1, :-2]
    interpolated += padded[..., 1:-1, 2:]
    interpolated *= np.float32(0.25)
    for channel in ("R", "B"):
        y, x = sites[channel]
        image[..., y::2, x::2] = interpolated[..., y::2, x::2]


def _extract_green_1x(raw: np.ndarray, is_color: bool, bayer_pattern: str) -> np.ndarray:
    if not is_color:
        return np.asarray(raw, dtype=np.float32)
    green = raw.astype(np.float32)
    _interpolate_bayer_green(green, bayer_channel_slices(bayer_pattern))
    return green


def _lunar_ap_sharpness(
    raw: np.ndarray,
    sites: Optional[dict[str, tuple[int, int]]],
    integral: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ap_size: int,
    raw_max: float,
) -> np.ndarray:
    """Evaluate the existing float64 integral-image score with one reusable table."""
    pixels = integral[1:, 1:]
    y0, y1, x0, x1 = bounds

    def rectangle_sums() -> np.ndarray:
        if pixels.shape[1] >= 1024:
            # A contiguous row update keeps the vertical prefix sum in the same order.
            for row in range(1, len(pixels)):
                pixels[row] += pixels[row - 1]
        else:
            np.cumsum(pixels, axis=0, out=pixels)
        np.cumsum(pixels, axis=1, out=pixels)
        return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]

    if sites is not None:
        g1_y, g1_x = sites["G1"]
        g2_y, g2_x = sites["G2"]
        h, w = pixels.shape
        g1 = raw[g1_y::2, g1_x::2][:h, :w]
        g2 = raw[g2_y::2, g2_x::2][:h, :w]
        if min(h, w) > 1:
            if sites["G1"] == (0, 1):
                energy = np.subtract(g1[:-1, :-1], g2[:-1, 1:], dtype=np.float32)
            else:
                energy = np.subtract(g1[:-1, 1:], g2[:-1, :-1], dtype=np.float32)
            np.square(energy, out=energy)
            energy += np.subtract(g1[1:, :-1], g2[:-1, :-1], dtype=np.float32) ** 2
            energy += np.subtract(g1[:-1, :-1], g2[:-1, :-1], dtype=np.float32) ** 2
            pixels[:-1, :-1] = energy
            pixels[-1, :-1] = energy[-1]
            pixels[:, -1] = pixels[:, -2]
            del energy
        else:
            pixels.fill(0.0)
        power = rectangle_sums()
        np.add(g1, g2, out=pixels, dtype=np.float32)
    else:
        pixels.fill(0.0)
        gx = np.subtract(raw[1:-1, 2:], raw[1:-1, :-2], dtype=np.float32)
        gy = np.subtract(raw[2:, 1:-1], raw[:-2, 1:-1], dtype=np.float32)
        np.square(gx, out=gx)
        np.square(gy, out=gy)
        np.add(gx, gy, out=pixels[1:-1, 1:-1], dtype=np.float32)
        del gx, gy
        power = rectangle_sums()
        np.maximum(raw, 0.0, out=pixels, dtype=np.float32)

    flux = rectangle_sums()
    area_fraction = ((y1 - y0) * (x1 - x0)) / (ap_size * ap_size)
    return np.sqrt(np.maximum(power, 0.0) * area_fraction) / np.maximum(flux, 1e-6 * raw_max) * 1e3


def _lunar_warp_patches(observations: np.ndarray, x: np.ndarray, y: np.ndarray, out: np.ndarray) -> None:
    """Resample the inner window of each patch at its current subpixel displacement."""
    side = out.shape[1]
    pad = (observations.shape[1] - side) // 2
    low, high = -float(pad) + 1e-3, float(pad) - 1.001
    x = np.minimum(high, np.fmax(low, x.astype(np.float64)))
    y = np.minimum(high, np.fmax(low, y.astype(np.float64)))
    ix = np.floor(x).astype(np.intp)
    iy = np.floor(y).astype(np.intp)
    wx = (x - ix).astype(np.float32)
    wy = (y - iy).astype(np.float32)
    omx, omy = np.float32(1.0) - wx, np.float32(1.0) - wy
    weights = zip(omy * omx, omy * wx, wy * omx, wy * wx)
    for patch, dest, x0, y0, (tl, tr, bl, br) in zip(observations, out, ix + pad, iy + pad, weights):
        x1, y1 = x0 + side, y0 + side
        np.multiply(tl, patch[y0:y1, x0:x1], out=dest)
        dest += tr * patch[y0:y1, x0 + 1:x1 + 1]
        dest += bl * patch[y0 + 1:y1 + 1, x0:x1]
        dest += br * patch[y0 + 1:y1 + 1, x0 + 1:x1 + 1]


def _refine_lunar_patches(
    observations: np.ndarray,
    template: np.ndarray,
    inverse_jacobian: np.ndarray,
    seed_x: np.ndarray,
    seed_y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    bias: np.ndarray,
    *,
    iterations: int,
    step_limit: float,
    shift_limit: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one existing inverse-compositional fitting stage for a group of frames."""
    count = len(observations)
    residual = np.empty((count, *template.shape), dtype=np.float32)
    for _ in range(iterations):
        _lunar_warp_patches(observations, seed_x + dx, seed_y + dy, residual)
        residual -= template[None, :, :]
        residual -= bias[:, None, None]
        update = residual.reshape(count, -1) @ inverse_jacobian
        step_x = np.clip(update[:, 0], -step_limit, step_limit)
        step_y = np.clip(update[:, 1], -step_limit, step_limit)
        dx = np.clip(dx + step_x, np.float32(-shift_limit), np.float32(shift_limit))
        dy = np.clip(dy + step_y, np.float32(-shift_limit), np.float32(shift_limit))
        bias += update[:, 2]
        if max(float(np.max(np.abs(step_x))), float(np.max(np.abs(step_y)))) < tolerance:
            break
    return dx, dy, residual


def _lunar_patch_correlations(
    warped: np.ndarray,
    weights: np.ndarray,
    weight_sum: float,
    reference_centered: np.ndarray,
    reference_power: float,
) -> np.ndarray:
    rows = warped.reshape(len(warped), -1)
    corr = np.empty(len(rows), dtype=np.float64)
    # Keep the float64 reductions row-by-row, using a small working set even for 256px APs.
    block = max(1, 262144 // rows.shape[1])
    for start in range(0, len(rows), block):
        end = min(start + block, len(rows))
        section = rows[start:end]
        means = np.sum(weights * section, axis=1, keepdims=True, dtype=np.float64) / weight_sum
        centered = section.astype(np.float64)
        centered -= means
        weighted = weights * centered
        variance = np.sum(weighted * centered, axis=1)
        weighted *= reference_centered
        corr[start:end] = np.sum(weighted, axis=1) / np.sqrt(np.maximum(variance, 1e-12) * reference_power)
    return corr


def _lunar_ap_grid(ref_1x: np.ndarray, ap_sz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ch, cw = ref_1x.shape
    half = ap_sz // 2
    step = max(16, (ap_sz // 4) * 2)

    xs_ap = list(range(half, cw - half + 1, step))
    if not xs_ap or xs_ap[-1] < cw - half:
        xs_ap.append(cw - half)
    ys_ap = list(range(half, ch - half + 1, step))
    if not ys_ap or ys_ap[-1] < ch - half:
        ys_ap.append(ch - half)

    def _smooth_binomial5(img: np.ndarray) -> np.ndarray:
        px = np.pad(img, ((0, 0), (2, 2)), mode="edge")
        tmp = (px[:, :-4] + np.float32(4.0) * px[:, 1:-3] + np.float32(6.0) * px[:, 2:-2] + np.float32(4.0) * px[:, 3:-1] + px[:, 4:]) * np.float32(1.0 / 16.0)
        py = np.pad(tmp, ((2, 2), (0, 0)), mode="edge")
        return (py[:-4, :] + np.float32(4.0) * py[1:-3, :] + np.float32(6.0) * py[2:-2, :] + np.float32(4.0) * py[3:-1, :] + py[4:, :]) * np.float32(1.0 / 16.0)

    ref_sm = _smooth_binomial5(_smooth_binomial5(ref_1x))
    gy_sm, gx_sm = np.gradient(ref_sm)
    np.hypot(gx_sm, gy_sm, out=gx_sm)
    gmag_sm = gx_sm
    del ref_sm, gy_sm

    # Estimate sensor noise floor directly on ref_1x[::2, ::2] via 2D Laplacian MAD
    s_sub = ref_1x[::2, ::2].astype(np.float64)
    if s_sub.shape[0] >= 4 and s_sub.shape[1] >= 4:
        lap = 4.0 * s_sub[1:-1, 1:-1] - s_sub[:-2, 1:-1] - s_sub[2:, 1:-1] - s_sub[1:-1, :-2] - s_sub[1:-1, 2:]
        np.abs(lap, out=lap)
        sigma_n = 1.4826 * float(np.median(lap, overwrite_input=True)) / math.sqrt(20.0)
        del lap
        noise_grad = 0.14 * sigma_n
    else:
        noise_grad = 0.0

    ap_coords = []
    tex_scores = []
    sky_patches = []
    stat_stride = max(1, max(ch, cw) // 512)
    surface_sample = ref_1x[::stat_stride, ::stat_stride]
    border = np.concatenate((surface_sample[0], surface_sample[-1], surface_sample[:, 0], surface_sample[:, -1]))
    sky_level = float(np.median(border))
    sky_sigma = 1.4826 * float(np.median(np.abs(border - sky_level)))
    bright = float(np.percentile(surface_sample, 98))
    contrast = bright - sky_level
    sky_upper = sky_level + max(5 * sky_sigma, 0.025 * contrast)
    sky_regions = None
    if contrast > max(12 * sky_sigma, 1e-9):
        sky_regions = border_connected(surface_sample <= sky_upper)
    for ay in ys_ap:
        for ax in xs_ap:
            patch_t = ref_1x[ay - half : ay + half, ax - half : ax + half]
            g_sub = gmag_sm[ay - half + 2 : ay + half - 2, ax - half + 2 : ax + half - 2]
            ap_coords.append((float(ax), float(ay)))
            tex_scores.append(float(np.sqrt(np.mean(g_sub * g_sub))) if g_sub.size else 0.0)
            sky_patches.append(bool(
                sky_regions is not None and sky_regions[ay // stat_stride, ax // stat_stride]
                and np.max(patch_t) <= sky_upper
            ))

    ap_centers = np.array(ap_coords, dtype=np.float64)  # (M, 2)
    tex_arr = np.array(tex_scores, dtype=np.float64)
    is_sky = np.array(sky_patches, dtype=bool)
    pos_tex = tex_arr[tex_arr > 0.0]
    if pos_tex.size > 0:
        k_top = max(3, min(pos_tex.size, int(math.ceil(0.02 * len(tex_arr)))))
        top_tex = float(np.mean(np.sort(pos_tex)[-k_top:]))
    else:
        top_tex = 0.0
    tex_thresh = max(0.06 * top_tex, 3.0 * noise_grad, 1e-9)
    has_texture = (tex_arr >= tex_thresh) & ~is_sky
    if not np.any(has_texture) and np.any((tex_arr > 0) & ~is_sky):
        # A faint feature can still carry a displacement estimate when the whole field is low contrast.
        has_texture[int(np.argmax(np.where(is_sky, -1.0, tex_arr)))] = True
    return ap_centers, has_texture, is_sky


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

    bin_f = 2 if max(ch, cw) <= 2048 else 4

    def _to_bin(arr: np.ndarray) -> np.ndarray:
        eh, ew = (arr.shape[0] // bin_f) * bin_f, (arr.shape[1] // bin_f) * bin_f
        cells = arr[:eh, :ew].reshape(eh // bin_f, bin_f, ew // bin_f, bin_f)
        return cells.mean(axis=(1, 3), dtype=np.float32)

    ref_b = _to_bin(dataset.crops[k_ref])
    bh_b, bw_b = ref_b.shape
    shifts_xy = dataset.centroids.copy()
    dx_crop = np.zeros(n, dtype=np.float64)
    dy_crop = np.zeros(n, dtype=np.float64)
    alphas = np.ones(n, dtype=np.float64)

    ref_cx_c = dataset.centroids[k_ref, 0] - dataset.origins[k_ref, 0]
    ref_cy_c = dataset.centroids[k_ref, 1] - dataset.origins[k_ref, 1]
    step_global = max(1, len(inc_idx) // 10)
    last_overlap = None
    prepared = None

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
        ix = int(round(dx_0 / bin_f))
        iy = int(round(dy_0 / bin_f))

        # Mutual overlap rectangle in binned coordinates:
        # mov(my, mx) aligns with ref(my - iy, mx - ix)
        rx0 = max(0, -ix)
        rx1 = min(bw_b, bw_b - ix)
        ry0 = max(0, -iy)
        ry1 = min(bh_b, bh_b - iy)
        if rx1 - rx0 >= 24 and ry1 - ry0 >= 24:
            ref_ov = ref_b[ry0:ry1, rx0:rx1]
            overlap = (rx0, rx1, ry0, ry1)
            if last_overlap != overlap:
                prepared = _prepare_phase_correlation(ref_ov)
                m_ref = max(float(np.mean(ref_ov)), 1e-6)
                last_overlap = overlap
            mov_b = _to_bin(dataset.crops[k])
            mov_ov = mov_b[ry0 + iy : ry1 + iy, rx0 + ix : rx1 + ix]
            rx_s, ry_s = _phase_corr_2d(ref_ov, mov_ov, prepared)
            dx_crop[k] = (ix + rx_s) * bin_f
            dy_crop[k] = (iy + ry_s) * bin_f
            alphas[k] = float(np.clip(float(np.mean(mov_ov)) / m_ref, 0.35, 2.5))
        else:
            dx_crop[k] = dx_0
            dy_crop[k] = dy_0

        shifts_xy[k, 0] = dataset.origins[k, 0] + cw / 2.0 + dx_crop[k]
        shifts_xy[k, 1] = dataset.origins[k, 1] + ch / 2.0 + dy_crop[k]

        if (j + 1) % step_global == 0 or (j + 1) == len(inc_idx):
            report(8 + int(18 * (j + 1) / max(len(inc_idx), 1)), f"月面配准：全局漂移锁定 {j + 1}/{len(inc_idx)} 帧...")
    del prepared

    # Normalize alphas median to 1.0
    med_al = max(float(np.median(alphas[inc_idx])), 1e-3)
    alphas /= med_al

    # 2. Build crisp 1x Green/Mono reference surface from k_ref (avoids unaligned seeing blur in template)
    report(28, "准备 1× 参考月面图并分布 AP 控制点...")
    sites = bayer_channel_slices(bayer_pattern) if is_color else None
    ref_1x = dataset.crops[k_ref].astype(np.float32)
    if sites is not None:
        _interpolate_bayer_green(ref_1x, sites)
    ref_1x /= np.float32(max(float(alphas[k_ref]), 1e-3))

    # 3. Auto AP sizing and noise-robust sky-excluding texture placement
    min_dim = min(ch, cw)
    if ap_size <= 0:
        if min_dim <= 640:
            ap_sz = 64
        elif min_dim <= 1200:
            ap_sz = 96
        elif min_dim <= 2000:
            ap_sz = 128
        elif min_dim <= 3000:
            ap_sz = 192
        else:
            ap_sz = 256
    else:
        ap_sz = int(ap_size)
    ap_sz = min((min_dim // 2) * 2, max(32, min((ap_sz // 2) * 2, ((min_dim - 8) // 2) * 2)))
    half = ap_sz // 2
    ap_centers, has_texture, is_sky = _lunar_ap_grid(ref_1x, ap_sz)

    M = len(ap_centers)
    n_tex = int(np.sum(has_texture))
    report(36, f"布置 {M} 个 AP 区块 ({ap_sz}×{ap_sz} px，高纹理 {n_tex} 个)，评估各区域局部锐度...")

    # 4. Score each AP from the visible portion of the frame with a reusable integral image.
    ap_quality = np.zeros((M, n), dtype=np.float64)
    ap_valid = np.zeros((M, n), dtype=bool)
    quality_bin = 2 if is_color else 1
    quality_size = ap_sz // quality_bin
    qh, qw = ch // quality_bin, cw // quality_bin
    integral = np.zeros((qh + 1, qw + 1), dtype=np.float64)
    step_q = max(1, len(inc_idx) // 10)
    for idx_j, k in enumerate(inc_idx):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        kx, ky = ap_centers[:, 0] + dx_crop[k], ap_centers[:, 1] + dy_crop[k]
        visible = (kx > -half) & (kx < cw + half) & (ky > -half) & (ky < ch + half)
        ap_valid[:, k] = visible
        if np.any(visible):
            y_start = np.rint(ky[visible] - half).astype(np.int32) // quality_bin
            x_start = np.rint(kx[visible] - half).astype(np.int32) // quality_bin
            bounds = (
                np.clip(y_start, 0, qh), np.clip(y_start + quality_size, 0, qh),
                np.clip(x_start, 0, qw), np.clip(x_start + quality_size, 0, qw),
            )
            ap_quality[visible, k] = _lunar_ap_sharpness(
                dataset.crops[k], sites, integral, bounds, quality_size, dataset.raw_max,
            )
        if (idx_j + 1) % step_q == 0 or (idx_j + 1) == len(inc_idx):
            report(36 + int(14 * (idx_j + 1) / max(len(inc_idx), 1)), f"月面配准：评估各 AP 局部锐度 {idx_j + 1}/{len(inc_idx)} 帧...")
    del integral

    # 5. Per-AP inverse-compositional LK for textured windows.
    report(52, f"逐块执行局部视宁度畸变拟合 ({n_tex} 个纹理 AP)...")
    ap_shifts = np.zeros((M, n, 2), dtype=np.float64)
    gy_ref, gx_ref = np.gradient(ref_1x)
    ap_c = ap_sz // 2
    pad_c = 4 if ap_c >= 16 else 3
    H_c = ap_c - 2 * pad_c
    use_stage1 = H_c >= 6
    if use_stage1:
        wc_flat = np.outer(np.hanning(H_c), np.hanning(H_c)).astype(np.float32).ravel()
        ones_c = np.ones(H_c * H_c, dtype=np.float32)
    pad = min(7, max(0, (ap_sz - 4) // 2))
    H = ap_sz - 2 * pad
    w_in_flat = np.outer(np.hanning(H), np.hanning(H)).astype(np.float32).ravel()
    sum_w_in = max(float(np.sum(w_in_flat, dtype=np.float64)), 1e-9)
    ones_in = np.ones(H * H, dtype=np.float32)
    inv_alphas = (1.0 / np.maximum(alphas, 1e-3)).astype(np.float32)
    inc_dx, inc_dy = dx_crop[inc_idx], dy_crop[inc_idx]

    def inverse_jacobian(gx, gy, weights, ones):
        jacobian = np.stack([-gx.ravel(), -gy.ravel(), ones], axis=0)
        weighted = jacobian * weights[None, :]
        hessian = (weighted @ jacobian.T).astype(np.float64) + np.diag([1e-6, 1e-6, 1e-6])
        return np.ascontiguousarray(np.linalg.solve(hessian, weighted.astype(np.float64)).astype(np.float32).T)

    def fit_batch(frames, px0, py0, seed_x, seed_y, coarse, template, fine_jacobian, dp_t, dp_t_ss):
        count = len(frames)
        obs = np.empty((count, ap_sz, ap_sz), dtype=np.float32)
        for j, (k, x, y) in enumerate(zip(frames, px0, py0)):
            obs[j] = dataset.crops[int(k), y:y + ap_sz, x:x + ap_sz]
        if sites is not None:
            _interpolate_bayer_green(obs, sites)
        obs *= inv_alphas[frames, None, None]

        dx = np.zeros(count, dtype=np.float32)
        dy = np.zeros(count, dtype=np.float32)
        bias = np.zeros(count, dtype=np.float32)
        if coarse is not None:
            obs_c = np.float32(0.25) * (obs[:, 0::2, 0::2] + obs[:, 0::2, 1::2] + obs[:, 1::2, 0::2] + obs[:, 1::2, 1::2])
            coarse_template, coarse_jacobian = coarse
            dx, dy, residual = _refine_lunar_patches(
                obs_c, coarse_template, coarse_jacobian, seed_x * np.float32(0.5), seed_y * np.float32(0.5),
                dx, dy, bias, iterations=3, step_limit=0.8, shift_limit=2.0, tolerance=5e-3,
            )
            del obs_c, residual

        dx, dy, warped = _refine_lunar_patches(
            obs, template, fine_jacobian, seed_x, seed_y, dx * np.float32(2.0), dy * np.float32(2.0), bias,
            iterations=4, step_limit=0.9, shift_limit=4.0, tolerance=2e-3,
        )
        _lunar_warp_patches(obs, seed_x + dx, seed_y + dy, warped)
        del obs
        corr = _lunar_patch_correlations(warped, w_in_flat, sum_w_in, dp_t, dp_t_ss)
        dx, dy = dx.astype(np.float64), dy.astype(np.float64)
        good = (corr >= 0.50) & (np.hypot(dx, dy) <= 3.9)
        return np.where(good, dx, 0.0), np.where(good, dy, 0.0), good

    def fit_ap(m):
        ax, ay = ap_centers[m]
        kx, ky = ax + inc_dx, ay + inc_dy
        # Local LK needs a complete window even when a partial AP can be projected by Drizzle.
        visible = ((kx >= half + 4) & (kx <= cw - half - 4)
                   & (ky >= half + 4) & (ky <= ch - half - 4))
        vis_k = inc_idx[visible]
        count = len(vis_k)
        if count < 2:
            yield 1.0
            return

        ax0, ay0 = int(round(ax - half)), int(round(ay - half))
        T = ref_1x[ay0:ay0 + ap_sz, ax0:ax0 + ap_sz]
        fine = np.s_[ay0 + pad:ay0 + ap_sz - pad, ax0 + pad:ax0 + ap_sz - pad]
        template = np.ascontiguousarray(ref_1x[fine])
        fine_jacobian = inverse_jacobian(gx_ref[fine], gy_ref[fine], w_in_flat, ones_in)
        coarse = None
        if use_stage1:
            T_c = np.float32(0.25) * (T[0::2, 0::2] + T[0::2, 1::2] + T[1::2, 0::2] + T[1::2, 1::2])
            gy_c, gx_c = np.gradient(T_c)
            inner_c = np.s_[pad_c:ap_c - pad_c, pad_c:ap_c - pad_c]
            coarse = (np.ascontiguousarray(T_c[inner_c]), inverse_jacobian(gx_c[inner_c], gy_c[inner_c], wc_flat, ones_c))
            del T_c, gy_c, gx_c

        tf_mean = float(np.sum(w_in_flat * template.ravel(), dtype=np.float64)) / sum_w_in
        dp_t = template.ravel().astype(np.float64) - tf_mean
        dp_t_ss = max(float(np.sum(w_in_flat * dp_t * dp_t)), 1e-12)
        x, y = kx[visible] - half, ky[visible] - half
        px0 = np.clip((np.rint(x).astype(np.int32) // 2) * 2, 0, cw - ap_sz)
        py0 = np.clip((np.rint(y).astype(np.int32) // 2) * 2, 0, ch - ap_sz)
        seed_x = (x - px0).astype(np.float32)
        seed_y = (y - py0).astype(np.float32)
        dx = np.zeros(count, dtype=np.float64)
        dy = np.zeros(count, dtype=np.float64)
        good = np.zeros(count, dtype=bool)
        # Preserve which frames share a convergence test, including the shorter last batch.
        chunk_sz = 64 if count > 128 else count
        for start in range(0, count, chunk_sz):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            end = min(start + chunk_sz, count)
            batch = slice(start, end)
            dx[batch], dy[batch], good[batch] = fit_batch(
                vis_k[batch], px0[batch], py0[batch], seed_x[batch], seed_y[batch],
                coarse, template, fine_jacobian, dp_t, dp_t_ss,
            )
            if end < count:
                yield (end - start) / count

        # Keep mean AP distortion zeroed across valid fits so global lunar geometry remains rigid.
        if np.any(good):
            dx[good] -= float(np.mean(dx[good]))
            dy[good] -= float(np.mean(dy[good]))
        ap_shifts[m, vis_k, 0] = dx
        ap_shifts[m, vis_k, 1] = dy
        yield (count - start) / count

    tex_indices = np.flatnonzero(has_texture)
    rep_step = max(1, min(10, n_tex // 30))
    progress = 0.0
    reported = 0
    # Adjacent APs overlap. On disk-backed footage, fit their batches in frame order
    # so the same mapped pages can serve several windows before the next batch.
    group_size = 8 if isinstance(dataset.crops, np.memmap) and len(inc_idx) > 128 else 1
    for start in range(0, n_tex, group_size):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        fits = (fit_ap(m) for m in tex_indices[start:start + group_size])
        for fractions in zip_longest(*fits, fillvalue=0.0):
            progress += sum(fractions)
            completed = min(n_tex, int(progress + 1e-7))
            if completed >= reported + rep_step or (completed == n_tex and completed > reported):
                report(52 + int(38 * completed / n_tex), f"月面 AP 局部对齐 {completed} / {n_tex}...")
                reported = completed
    del gy_ref, gx_ref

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

    # 7. Summarize the same per-AP quality scores without a second AP-by-frame matrix.
    q_sharp = np.zeros(n, dtype=np.float64)
    nrmse = np.zeros(n, dtype=np.float64)
    per_frame_ap_z = np.zeros(n, dtype=np.float64)
    median_q = np.zeros(M, dtype=np.float64)
    scale_q = np.ones(M, dtype=np.float64)
    enough_frames = np.count_nonzero(ap_valid, axis=1) >= 3
    for m in np.flatnonzero(enough_frames):
        sub_q = ap_quality[m, ap_valid[m]]
        q25, q75 = np.percentile(sub_q, [25, 75])
        iqr = float(q75 - q25)
        median_q[m] = float(np.median(sub_q))
        scale_q[m] = iqr if iqr > 1e-9 else max(float(np.std(sub_q)), 1e-9)
    for k in inc_idx:
        vis_k = ap_valid[:, k]
        if np.any(vis_k):
            quality = ap_quality[vis_k, k]
            q_sharp[k] = float(np.mean(quality))
            nrmse[k] = float(np.median(np.hypot(ap_shifts[vis_k, k, 0], ap_shifts[vis_k, k, 1])))
            local_z = (quality - median_q[vis_k]) / scale_q[vis_k]
            local_z[~enough_frames[vis_k]] = 0.0
            per_frame_ap_z[k] = float(np.mean(local_z))

    sub = dataset.lap_norm[inc_idx]
    q25, q75 = np.percentile(sub, [25, 75])
    iqr = float(q75 - q25)
    scale_v = iqr if iqr > 1e-9 else max(float(np.std(sub)), 1e-9)
    global_z = (dataset.lap_norm - float(np.median(sub))) / scale_v
    quality_score = 0.65 * per_frame_ap_z + 0.35 * global_z

    # 8. Measure sensor-fixed chromatic geometry on raw CFA samples.
    rgb_offsets = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    rgb_scales = (1.0, 1.0, 1.0)
    if is_color:
        report(93, "用多帧 CFA 切片估计 RGB 位移与倍率...")
        rgb_offsets, rgb_scales = estimate_bayer_chromatic_alignment(dataset, bayer_pattern, cancel_flag)

    lunar_data = LunarAPData(
        ap_centers=ap_centers,
        ap_size=int(ap_sz),
        ap_shifts=ap_shifts,
        ap_quality=ap_quality,
        ap_valid=ap_valid,
        ref_frame_idx=int(k_ref),
        has_texture=has_texture,
        is_sky=is_sky,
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
        rgb_scales=rgb_scales,
        aligned_frames=dataset.included.copy(),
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
    roi_sz = min(224, (min(ch, cw) // 2) * 2)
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


def _compact_target_signal(dataset: ExtractedDataset, k: int, is_color: bool, bayer_pattern: str) -> np.ndarray:
    source = _extract_green_1x(dataset.crops[k], is_color, bayer_pattern)
    bg = dataset.bg_vals[k, 1:3].mean() if is_color else dataset.bg_vals[k, 0]
    source = source - np.float32(bg)
    if dataset.static_masks is not None:
        source[~dataset.static_masks[k]] = 0.0
    return source


def _center_target_signal(
    signal: np.ndarray, center: np.ndarray, yy: np.ndarray, xx: np.ndarray,
) -> np.ndarray:
    h, w = signal.shape
    x, y = xx + center[0], yy + center[1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return np.where(inside, _sample_bilinear_batch(signal, y, x), 0.0)


def _seed_transit_shifts(
    dataset: ExtractedDataset, indices: np.ndarray, is_color: bool, bayer_pattern: str,
    cancel_flag: Optional[Callable[[], bool]],
) -> np.ndarray:
    """Match centered silhouettes before the local Bayer refinement."""
    shifts = dataset.centroids.copy()
    if indices.size < 2:
        return shifts
    h, w = dataset.crop_h, dataset.crop_w
    yy, xx = np.mgrid[:h, :w]
    yy, xx = yy - h / 2, xx - w / 2

    def centered(k: int) -> np.ndarray:
        source = _compact_target_signal(dataset, k, is_color, bayer_pattern)
        floor = max(0.015 * dataset.raw_max, 0.06 * float(source.max()))
        signal = np.sqrt(np.maximum(source - floor, 0.0))
        return _center_target_signal(signal, shifts[k] - dataset.origins[k], yy, xx)

    middle = indices[indices.size // 4 : indices.size - indices.size // 4]
    ref_idx = int(middle[np.argmax(dataset.lap_norm[middle])])
    reference = centered(ref_idx)
    if not np.any(reference):
        return shifts
    for k in indices[indices != ref_idx]:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        moving = centered(int(k))
        if np.any(moving):
            dy, dx = _fft_shift_2d(reference, moving, upsample=12)
            if math.hypot(dx, dy) <= min(h, w) / 3:
                shifts[k] += (dx, dy)
    return shifts


def _refine_shared_target_structure(
    dataset: ExtractedDataset, indices: np.ndarray, shifts: np.ndarray, is_color: bool, bayer_pattern: str,
    cancel_flag: Optional[Callable[[], bool]],
) -> None:
    """Refine relative shifts against structure shared by several centered frames."""
    h, w = dataset.crop_h, dataset.crop_w
    yy, xx = np.mgrid[:h, :w]
    yy, xx = yy - h / 2, xx - w / 2
    is_planet = dataset.mode == "planet"
    # Distant sky and companions should have less influence on the planet's alignment.
    window = np.exp(-(xx**2 + yy**2) / (2 * (0.15 * min(h, w))**2)) if is_planet else None
    max_correction = 4.5 if is_planet else 2.0
    frequency_sq = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None, :] ** 2
    decay = -2 * np.pi ** 2 * frequency_sq
    # Suppress pixel-scale noise and diffuse glow while retaining the target's structure.
    bandpass = np.exp(1.3 ** 2 * decay) - np.exp(9.0 ** 2 * decay)

    def features(k: int) -> np.ndarray:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        source = _compact_target_signal(dataset, k, is_color, bayer_pattern)
        center = shifts[k] - dataset.origins[k]
        if is_planet:
            centered = _center_target_signal(source, center, yy, xx)
            centered = np.sqrt(np.maximum(centered / dataset.raw_max - 0.015, 0.0))
        else:
            signal = np.log1p(8.0 * np.maximum(source / dataset.raw_max - 0.015, 0.0))
            centered = _center_target_signal(signal, center, yy, xx)
        detail = np.fft.irfft2(np.fft.rfft2(centered) * bandpass, s=(h, w))
        if window is not None:
            detail *= window
        return detail / max(float(np.sqrt(np.sum(detail ** 2))), 1e-12)

    reference_indices = indices[np.linspace(0, indices.size - 1, min(indices.size, 16), dtype=int)]
    references = {int(k): features(int(k)) for k in reference_indices}
    reference = np.mean(list(references.values()), axis=0)
    reference_norm = float(np.sqrt(np.sum(reference ** 2)))
    if reference_norm < 1e-12:
        return
    reference /= reference_norm

    accepted = []
    corrections = []
    for k in indices:
        moving = references.get(k)
        if moving is None:
            moving = features(int(k))
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        # Keep the previous estimate when a frame does not share the reference's structure.
        if np.sum(reference * moving) >= 0.65:
            dy, dx = _fft_shift_2d(reference, moving, upsample=48)
            if math.hypot(dx, dy) <= max_correction:
                accepted.append(k)
                corrections.append((dx, dy))
    if len(accepted) >= 3:
        # A common correction changes only the framing, so keep the existing group center.
        offsets = np.asarray(corrections)
        shifts[accepted] += offsets - np.median(offsets, axis=0)


def _structural_coherence(
    dataset: ExtractedDataset, indices: np.ndarray, shifts: np.ndarray, is_color: bool, bayer_pattern: str,
    cancel_flag: Optional[Callable[[], bool]],
) -> float:
    """Measure inter-frame 1x bandpass structural coherence S in [0, 1] without Drizzle hole artifacts."""
    h, w = dataset.crop_h, dataset.crop_w
    yy, xx = np.mgrid[:h, :w]
    yy, xx = yy - h / 2, xx - w / 2
    freq_sq = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None, :] ** 2
    bandpass = np.exp(-2 * np.pi ** 2 * 1.0 ** 2 * freq_sq) - np.exp(-2 * np.pi ** 2 * 7.0 ** 2 * freq_sq)
    total = np.zeros((h, w), dtype=np.float64)
    count = 0
    for k in indices:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        src = _compact_target_signal(dataset, int(k), is_color, bayer_pattern)
        sig = np.log1p(8.0 * np.maximum(src / dataset.raw_max - 0.015, 0.0))
        cen = _center_target_signal(sig, shifts[int(k)] - dataset.origins[int(k)], yy, xx)
        det = np.fft.irfft2(np.fft.rfft2(cen) * bandpass, s=(h, w))
        nrm = float(np.sqrt(np.sum(det ** 2)))
        if nrm > 1e-12:
            det /= nrm
            total += det
            count += 1
    if not count:
        return 0.0
    total /= count
    return float(np.sqrt(np.sum(total * total)))


def _score_transit_detail(
    dataset: ExtractedDataset, shifts: np.ndarray, model: np.ndarray, is_color: bool, bayer_pattern: str,
    cancel_flag: Optional[Callable[[], bool]],
) -> np.ndarray:
    """Compare fine structure to broad contrast on the aligned subject, with a sky noise estimate."""
    h, w = dataset.crop_h, dataset.crop_w
    yy, xx = np.mgrid[:h, :w]
    yy, xx = yy - h / 2, xx - w / 2
    decay = -2 * np.pi**2 * (np.fft.fftfreq(h)[:, None]**2 + np.fft.rfftfreq(w)[None, :]**2)
    fine_band = np.exp(0.75**2 * decay) - np.exp(1.5**2 * decay)
    broad_band = np.exp(3.0**2 * decay) - np.exp(6.0**2 * decay)

    def filter_image(spectrum: np.ndarray, transfer: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(spectrum * transfer, s=(h, w), axes=(-2, -1))

    reference = _sample_bilinear_batch(model[..., 1 if is_color else 0],
                                        2 * yy + model.shape[0] / 2, 2 * xx + model.shape[1] / 2)
    signal = filter_image(np.fft.rfft2(reference), np.exp(2.0**2 * decay))
    peak = float(signal.max())
    foreground = signal > max(0.12 * peak, 0.004 * dataset.raw_max)
    sky = signal < 0.02 * peak
    sky[:8] = sky[-8:] = False
    sky[:, :8] = sky[:, -8:] = False
    min_subject_samples = max(16, int(0.65 * np.count_nonzero(foreground)))
    scores = np.zeros(len(dataset.crops), dtype=np.float64)
    for k in range(len(scores)):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        center = shifts[k] - dataset.origins[k]
        roi, sky_roi = foreground, sky
        if dataset.static_masks is not None:
            valid = ~_dilate_mask(~dataset.static_masks[k], radius=3)
            centered_valid = _center_target_signal(valid, center, yy, xx) > 0.99
            roi, sky_roi = foreground & centered_valid, sky & centered_valid
        if np.count_nonzero(roi) < min_subject_samples:
            continue
        source = _compact_target_signal(dataset, k, is_color, bayer_pattern)
        spectrum = np.fft.rfft2(_center_target_signal(source, center, yy, xx))
        fine = filter_image(spectrum, fine_band)
        broad = filter_image(spectrum, broad_band)
        sky_values = fine[sky_roi]
        noise = np.median(np.abs(sky_values - np.median(sky_values))) / 0.67449 if sky_values.size >= 32 else 0.0
        fine_power = max(0.0, float(np.mean(fine[roi]**2) - noise**2))
        broad_power = max(float(np.mean(broad[roi]**2)), 1e-12)
        scores[k] = math.sqrt(fine_power / broad_power)
    return scores


def align_and_score(
    dataset: ExtractedDataset,
    is_color: bool,
    bayer_pattern: str,
    ap_size: int = 0,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> AlignmentResult:
    """Run iterative Bayer-exact/Mono subpixel alignment, quality scoring, and RGB dispersion measurement."""
    is_color = is_color and dataset.rgb_crops is None
    if min(dataset.crop_h, dataset.crop_w) < 2:
        raise ValueError("用于配准的画幅宽度和高度至少需要 2 个像素")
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
    if dataset.mode == "transit":
        report(8, "凌过模式：匹配完整目标轮廓...")
        shifts_xy = _seed_transit_shifts(dataset, inc_idx, is_color, bayer_pattern, cancel_flag)
    med_fl = max(float(np.median(dataset.fluxes[inc_idx])), min(1.0, dataset.raw_max / 255.0))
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

    thresh_c = _minimum_signal(dataset.raw_max)
    yy_o, xx_o = np.mgrid[0:out_size, 0:out_size]

    n_passes = 6
    for it in range(n_passes):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        use_idx = model_sub_early if it < 2 else model_sub_late
        pf = 0.85 if it < 2 else (0.72 if it < 4 else 0.65)
        model = _quick_drizzle_model(dataset, shifts_xy, alphas, use_idx, is_color, bayer_pattern, out_size, pixfrac=pf)
        shifts_xy, alphas, max_move = _refine_shifts_batch(
            dataset, shifts_xy, alphas, model, is_color, bayer_pattern, out_size, inc_idx
        )

        # Re-center only after consuming this model in its original coordinate system.
        lum = model.mean(axis=-1)
        mc = lum > thresh_c
        if np.any(mc):
            cy_o = float((lum[mc] * yy_o[mc]).sum() / lum[mc].sum())
            cx_o = float((lum[mc] * xx_o[mc]).sum() / lum[mc].sum())
            dx_rec = (cx_o - out_size / 2.0) / 2.0
            dy_rec = (cy_o - out_size / 2.0) / 2.0
            shifts_xy[inc_idx, 0] += dx_rec
            shifts_xy[inc_idx, 1] += dy_rec

        med_al = max(float(np.median(alphas[inc_idx])), 1e-3)
        alphas /= med_al
        pct = 10 + int(65 * (it + 1) / n_passes)
        report(pct, f"亚像素迭代配准第 {it + 1}/{n_passes} 轮：最大更新 {max_move:.4f} px")
        if max_move < 0.008 and it >= 3:
            break

    if cancel_flag and cancel_flag():
        raise InterruptedError("已取消")

    if dataset.mode == "transit" and inc_idx.size >= 3:
        report(78, "检验凌过共有结构精修是否提升结构一致性…")
        s_gn = _structural_coherence(dataset, inc_idx, shifts_xy, is_color, bayer_pattern, cancel_flag)
        cand_shifts = shifts_xy.copy()
        _refine_shared_target_structure(dataset, inc_idx, cand_shifts, is_color, bayer_pattern, cancel_flag)
        s_cand = _structural_coherence(dataset, inc_idx, cand_shifts, is_color, bayer_pattern, cancel_flag)
        var_ratio = (1.0 - s_cand * s_cand) / max(1.0 - s_gn * s_gn, 1e-9)
        if var_ratio <= 0.85 and (s_cand - s_gn) >= 0.004:
            shifts_xy = cand_shifts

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
    if dataset.mode == "transit" and inc_idx.size >= 3:
        detail = _score_transit_detail(dataset, shifts_xy, ref_model, is_color, bayer_pattern, cancel_flag)
        if np.count_nonzero(detail[inc_idx]) >= 3:
            quality_score = 0.80 * robust_z(detail) - 0.20 * robust_z(nrmse)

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
        aligned_frames=dataset.included.copy(),
    )
