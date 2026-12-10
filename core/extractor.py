"""Fast frame extraction, target tracking, static-object masking, and Bayer-safe sharpness scoring."""

from __future__ import annotations

import math
import os
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .io_formats import FrameSequence, bayer_channel_slices

warnings.filterwarnings("ignore", category=RuntimeWarning)

_CROP_MEMMAP_THRESHOLD = 1_200_000_000


@dataclass
class ExtractedDataset:
    source_path: str
    mode: str                    # "planet", "lunar", or "transit"
    is_color: bool
    bayer_pattern: str
    crop_size: int
    raw_max: float
    frame_names: list[str]
    crops: np.ndarray            # (N, H, W) raw pixels or the green plane of RGB crops, top-down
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
    static_masks: Optional[np.ndarray]  # (N, H, W) bool (True=valid input sample) or None
    static_centers: list[Tuple[float, float]]
    sensor_width: int
    sensor_height: int
    crop_h: int = 0
    crop_w: int = 0
    _memmap_path: Optional[str] = None
    rgb_crops: Optional[np.ndarray] = None  # (N, 3, H, W), shares storage with crops
    rgb_bg_vals: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.crop_h <= 0:
            self.crop_h = self.crops.shape[1] if self.crops.ndim == 3 else self.crop_size
        if self.crop_w <= 0:
            self.crop_w = self.crops.shape[2] if self.crops.ndim == 3 else self.crop_size

    def close(self) -> None:
        """Release temporary memmap backing file if used."""
        mm = getattr(self, "_memmap_path", None)
        if mm:
            try:
                if isinstance(self.crops, np.memmap):
                    self.crops._mmap.close()
            except Exception:
                pass
            try:
                if os.path.exists(mm):
                    os.unlink(mm)
            except Exception:
                pass
            self._memmap_path = None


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


def find_timestamp_regions(image: np.ndarray, raw_max: float) -> list[tuple[slice, slice]]:
    """Locate opaque black timestamp strips with bright glyphs at a horizontal sensor edge."""
    h = image.shape[0]
    depth = min(96, h // 6)
    regions = []
    if depth < 12:
        return regions

    for bottom in (False, True):
        strip = image[-depth:][::-1] if bottom else image[:depth]
        black = strip <= 0.002 * raw_max
        edge_columns = black[:4].sum(axis=0) >= 3
        runs = np.flatnonzero(np.diff(np.r_[False, edge_columns, False])).reshape(-1, 2)
        for x0, x1 in runs:
            if x1 - x0 < 32:
                continue
            # The box has a straight boundary with ordinary sky on its interior side.
            sky = black[:, x0:x1].mean(axis=1) < 0.25
            ends = np.flatnonzero(sky[:-2] & sky[1:-1] & sky[2:])
            if not ends.size:
                continue
            height = ends[0]
            if height < 8 or x1 - x0 < 4 * height:
                continue
            glyphs = strip[:height, x0:x1] > 0.55 * raw_max
            glyph_runs = np.count_nonzero(np.diff(np.r_[False, glyphs.any(axis=0), False])) // 2
            if glyph_runs < 4 or np.count_nonzero(glyphs.any(axis=1)) < 5:
                continue
            rows = slice(h - height, h) if bottom else slice(0, height)
            regions.append((rows, slice(x0, x1)))
    return regions


def _binned_2x2_sum(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    eh, ew = (h // 2) * 2, (w // 2) * 2
    return (
        image[0:eh:2, 0:ew:2] + image[0:eh:2, 1:ew:2]
        + image[1:eh:2, 0:ew:2] + image[1:eh:2, 1:ew:2]
    )


def brightest_binned_pixel(
    image: np.ndarray, excluded: Sequence[tuple[slice, slice]] = (), *, y_offset: int = 0, x_offset: int = 0,
) -> tuple[int, int]:
    """Locate a Bayer-invariant peak in (y, x) sensor coordinates, ignoring overlay boxes."""
    binned = _binned_2x2_sum(image)
    eh, ew = 2 * binned.shape[0], 2 * binned.shape[1]
    for rows, cols in excluded:
        top = max(0, rows.start - y_offset)
        bottom = min(eh, rows.stop - y_offset)
        left = max(0, cols.start - x_offset)
        right = min(ew, cols.stop - x_offset)
        if bottom > top and right > left:
            binned[top // 2:(bottom + 1) // 2, left // 2:(right + 1) // 2] = -np.inf
    y, x = np.unravel_index(np.argmax(binned), binned.shape)
    return y_offset + 2 * int(y), x_offset + 2 * int(x)


@dataclass(frozen=True)
class _PlanetGuide:
    rows: slice
    cols: slice
    peak_y: int
    peak_x: int
    reference: np.ndarray
    peak_signal: float


def _bin_planet_signal(
    image: np.ndarray, excluded: Sequence[tuple[slice, slice]], *, y_offset: int = 0, x_offset: int = 0,
) -> np.ndarray:
    """Average each 4x4 block so the guide samples all Bayer colors with equal phase coverage."""
    h, w = image.shape[0] // 4, image.shape[1] // 4
    blocks = image[:4 * h, :4 * w].reshape(h, 4, w, 4)
    binned = blocks.mean(axis=(1, 3), dtype=np.float32)
    binned -= np.median(binned)
    for rows, cols in excluded:
        top, bottom = max(0, rows.start - y_offset), min(4 * h, rows.stop - y_offset)
        left, right = max(0, cols.start - x_offset), min(4 * w, cols.stop - x_offset)
        if bottom > top and right > left:
            binned[top // 4:(bottom + 3) // 4, left // 4:(right + 3) // 4] = 0.0
    return binned


def _planet_tracking_guide(
    samples: np.ndarray, raw_max: float, radius: int,
) -> Optional[_PlanetGuide]:
    """Locate a source that remains in the same neighborhood across the sequence."""
    # Use the lower middle sample so a source must persist through more than half the frames.
    midpoint = (len(samples) - 1) // 2
    persistent = np.partition(samples, midpoint, axis=0)[midpoint]
    h, w = persistent.shape
    padded = np.pad(persistent, 1, mode="edge")
    smoothed = sum(padded[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) / 9.0
    y, x = np.unravel_index(np.argmax(smoothed), smoothed.shape)
    signal = float(smoothed[y, x])
    noise = float(np.median(np.abs(persistent[::2, ::2])))
    if signal < max(6.0 * noise, 0.004 * raw_max):
        return None
    left, right = max(0, x - radius), min(w, x + radius + 1)
    top, bottom = max(0, y - radius), min(h, y + radius + 1)
    peaks = samples[:, top:bottom, left:right].max(axis=(1, 2))
    # Keep the unrestricted search for long drift that carries the target out of this window.
    if float(peaks.min()) < 0.35 * signal:
        return None

    template = persistent[top:bottom, left:right]
    peak_signal = float(template.max())
    reference = np.sqrt(np.maximum(template - 0.08 * peak_signal, 0.0))
    return _PlanetGuide(slice(4 * top, 4 * bottom), slice(4 * left, 4 * right),
                        4 * y + 2, 4 * x + 2, reference, peak_signal)


def _locate_planet(
    signal: np.ndarray, y_offset: int, guide: _PlanetGuide, excluded: Sequence[tuple[slice, slice]],
) -> tuple[int, int]:
    rows, cols = guide.rows, guide.cols
    patch = signal[rows.start - y_offset:rows.stop - y_offset, cols]
    current = _bin_planet_signal(patch, excluded, y_offset=rows.start, x_offset=cols.start)
    # A bright crossing object may enter the window. Limit its leverage and match the planet's shape.
    current = np.minimum(current, 1.6 * guide.peak_signal)
    current = np.sqrt(np.maximum(current - 0.08 * guide.peak_signal, 0.0))
    dx, dy = _phase_corr_2d(guide.reference, current)
    py, px = guide.peak_y, guide.peak_x
    if math.hypot(dx, dy) < min(current.shape) / 3:
        py += 2 * round(2 * dy)
        px += 2 * round(2 * dx)
    py = min(max(py, rows.start), rows.stop - 2)
    px = min(max(px, cols.start), cols.stop - 2)
    y0, y1 = max(rows.start, py - 10), min(rows.stop, py + 12)
    x0, x1 = max(cols.start, px - 10), min(cols.stop, px + 12)
    return brightest_binned_pixel(signal[y0 - y_offset:y1 - y_offset, x0:x1], excluded,
                                   y_offset=y0, x_offset=x0)


def _planet_intruder_mask(crop: np.ndarray, peak: float) -> Optional[np.ndarray]:
    """Mask a second, much brighter source in a crop of the tracked planet."""
    bright = _binned_2x2_sum(crop) > 8.0 * peak
    if not np.any(bright):
        return None
    # Also mask the immediate halo of the brighter source.
    bright = _dilate_mask(bright, radius=7)
    return bright.repeat(2, axis=0).repeat(2, axis=1)


def _transit_center(signal: np.ndarray, x: int, y: int, crop_w: int, crop_h: int) -> tuple[float, float]:
    """Get a coarse center from the moving silhouette surrounding its initial peak."""
    rx, ry = min(256, crop_w), min(256, crop_h)
    x0, x1 = max(0, x - rx), min(signal.shape[1], x + rx + 1)
    y0, y1 = max(0, y - ry), min(signal.shape[0], y + ry + 1)
    patch = signal[y0:y1, x0:x1]
    # Compress the brighter features so a single saturated panel cannot set the center.
    weights = np.sqrt(np.maximum(patch - 0.10 * float(patch.max()), 0.0))
    total = float(weights.sum())
    if total <= 0.0:
        return float(x), float(y)
    return (
        float(weights.sum(axis=0) @ np.arange(x0, x1) / total),
        float(weights.sum(axis=1) @ np.arange(y0, y1) / total),
    )


def _prepare_phase_correlation(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = ref.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    r0 = (ref - float(np.mean(ref))) * win
    f1 = np.fft.rfft2(r0)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfft_freq(w)[None, :] if hasattr(np.fft, "rfft_freq") else np.fft.rfftfreq(w)[None, :]
    lp = np.exp(-0.5 * (fy * fy + fx * fx) / (0.28 ** 2))
    return win, np.conj(f1), lp


def _phase_corr_2d(
    ref: np.ndarray,
    mov: np.ndarray,
    prepared: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[float, float]:
    """Subpixel FFT phase correlation returning (dx, dy) displacement of `mov` relative to `ref`."""
    h, w = ref.shape
    if h < 8 or w < 8:
        return 0.0, 0.0
    win, conjugate_ref, lp = _prepare_phase_correlation(ref) if prepared is None else prepared
    m0 = (mov - float(np.mean(mov))) * win
    cp = np.fft.rfft2(m0) * conjugate_ref
    mag = np.abs(cp)
    cc = np.fft.irfft2((cp / np.maximum(mag, 1e-9)) * lp, s=(h, w))
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    ym, y0, yp = float(cc[(iy - 1) % h, ix]), float(cc[iy, ix]), float(cc[(iy + 1) % h, ix])
    xm, x0, xp = float(cc[iy, (ix - 1) % w]), float(cc[iy, ix]), float(cc[iy, (ix + 1) % w])
    denom_y = ym - 2.0 * y0 + yp
    denom_x = xm - 2.0 * x0 + xp
    dy_sub = float(np.clip(0.5 * (ym - yp) / denom_y, -0.5, 0.5)) if abs(denom_y) > 1e-12 else 0.0
    dx_sub = float(np.clip(0.5 * (xm - xp) / denom_x, -0.5, 0.5)) if abs(denom_x) > 1e-12 else 0.0
    sy = (iy - h if iy > h // 2 else iy) + dy_sub
    sx = (ix - w if ix > w // 2 else ix) + dx_sub
    return float(sx), float(sy)


def _outer_sky_mask(shape: tuple[int, int], static_mask: Optional[np.ndarray]) -> np.ndarray:
    ch, cw = shape
    border = np.zeros(shape, dtype=bool)
    mb_y, mb_x = min(12, ch // 6), min(12, cw // 6)
    border[:mb_y, :] = True
    border[-mb_y:, :] = True
    border[:, :mb_x] = True
    border[:, -mb_x:] = True
    if static_mask is not None:
        valid = border & static_mask
        if np.count_nonzero(valid) >= 40:
            return valid
    return border


def _compute_sharpness_and_bg(
    crop: np.ndarray,
    lcy: int,
    lcx: int,
    is_color: bool,
    bayer_pattern: str,
    static_mask: Optional[np.ndarray],
    raw_max: float,
    mode: str = "planet",
) -> Tuple[float, float, float, np.ndarray]:
    """
    Compute Bayer-safe (or Mono) sharpness metrics and outer-border sky medians.
    For color: uses diagonal adjacent Green pixels (exact distance sqrt(2) px, zero Bayer bias).
    For lunar mode: sets bg=0 (no sky subtraction on illuminated surface) and scores interior terrain.
    """
    ch, cw = crop.shape
    f_crop = crop.astype(np.float64)

    if mode == "lunar":
        bg = np.zeros(4 if is_color else 1, dtype=np.float64)
        mean_bg = 0.0
        # Measure interior surface sharpness across up to central 640x640 (fast & Bayer-even aligned)
        bh = min(640, max(16, (((ch * 7) // 10) // 2) * 2))
        bw = min(640, max(16, (((cw * 7) // 10) // 2) * 2))
        by0 = max(0, ((ch - bh) // 4) * 2)
        bx0 = max(0, ((cw - bw) // 4) * 2)
        by1 = min(ch, by0 + bh)
        bx1 = min(cw, bx0 + bw)
        s = np.maximum(f_crop[by0:by1, bx0:bx1], 0.0)
    else:
        # Outer 12-px border sky background per channel
        b_valid = _outer_sky_mask((ch, cw), static_mask)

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

        # Central 56x56 (or smaller) even-aligned sharpness box around local peak
        half_by = max(8, (min(28, (ch // 2) - 4) // 2) * 2)
        half_bx = max(8, (min(28, (cw // 2) - 4) // 2) * 2)
        by0 = max(0, min(ch - 2 * half_by, ((lcy - half_by) // 2) * 2))
        bx0 = max(0, min(cw - 2 * half_bx, ((lcx - half_bx) // 2) * 2))
        by1 = min(ch, by0 + 2 * half_by)
        bx1 = min(cw, bx0 + 2 * half_bx)
        s = np.maximum(f_crop[by0:by1, bx0:bx1] - mean_bg, 0.0)
        if static_mask is not None:
            s[~static_mask[by0:by1, bx0:bx1]] = 0.0

    if is_color:
        slices = bayer_channel_slices(bayer_pattern)
        g1 = s[slices["G1"][0] :: 2, slices["G1"][1] :: 2]
        g2 = s[slices["G2"][0] :: 2, slices["G2"][1] :: 2]
        gh = min(g1.shape[0], g2.shape[0])
        gw = min(g1.shape[1], g2.shape[1])
        g1 = g1[:gh, :gw]
        g2 = g2[:gh, :gw]
        if slices["G1"] == (0, 1):
            dg_a = g1 - g2
            dg_b = g1[:, :-1] - g2[:, 1:]
            dg_c = g1[1:, :] - g2[:-1, :]
            dg_d = g1[1:, :-1] - g2[:-1, 1:]
            lap_g = 4.0 * g2[:-1, 1:] - (g1[:-1, 1:] + g1[:-1, :-1] + g1[1:, 1:] + g1[1:, :-1])
        else:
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


def _relative_capture_times(timestamps: np.ndarray) -> np.ndarray:
    observed = np.flatnonzero(np.isfinite(timestamps))
    frames = np.arange(len(timestamps), dtype=np.float64)
    if not observed.size:
        return frames / 30.0

    times = timestamps[observed] - timestamps[observed[0]]
    if observed.size == len(timestamps):
        return times

    # Preserve measured times and infer only the missing frames.
    intervals = np.diff(times) / np.diff(observed)
    rising = intervals[intervals > 0]
    period = float(np.median(rising)) if rising.size else 1.0 / 30.0
    filled = np.interp(frames, observed, times)
    before, after = frames < observed[0], frames > observed[-1]
    filled[before] = times[0] + (frames[before] - observed[0]) * period
    filled[after] = times[-1] + (frames[after] - observed[-1]) * period
    return filled - filled[0]


def extract_sequence(
    seq: FrameSequence,
    mode: str,
    is_color: bool,
    bayer_pattern: str,
    crop_size: int = -2,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> ExtractedDataset:
    """
    Extract centered even-origin crops (or full native sensor frames when crop_size == -2).
    mode: "planet" (compact target), "lunar" (extended surface + drift), or "transit" (fast burst like ISS).
    crop_size: -2 = native rectangular resolution, 0 = max even square, >0 = square pixels.
    """
    with ExitStack() as cleanup:
        dataset = _extract_sequence(seq, mode, is_color, bayer_pattern, crop_size, progress_cb, cancel_flag, cleanup)
        cleanup.pop_all()  # The dataset now owns the backing file.
        return dataset


def _extract_sequence(seq, mode, is_color, bayer_pattern, crop_size, progress_cb, cancel_flag, cleanup):
    n_frames = len(seq)
    h, w = seq.height, seq.width
    rgb_input = seq.is_rgb
    if rgb_input:
        is_color = False  # RGB already has a complete sample at every pixel in each channel.
    h_even = (h // 2) * 2
    w_even = (w // 2) * 2
    max_sq = min(h_even, w_even)
    if max_sq < 2:
        raise ValueError("原始帧的宽度和高度至少需要 2 个像素")
    if int(crop_size) == -2:
        crop_h, crop_w = h_even, w_even
    elif int(crop_size) <= 0:
        crop_h = crop_w = max_sq
    else:
        cs = min(max_sq, max(32, (int(crop_size) // 2) * 2))
        crop_h = crop_w = cs
    is_native_full = (crop_h == h_even) and (crop_w == w_even)
    half_crop_y = crop_h // 2
    half_crop_x = crop_w // 2
    crop_size_out = max(crop_h, crop_w)
    raw_max = seq.raw_max

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    def tracking_plane(frame: np.ndarray) -> np.ndarray:
        return frame[..., 1] if rgb_input else frame

    report(2, f"准备提取 {n_frames} 帧 ({w}×{h} -> {crop_w}×{crop_h})...")
    arr0, _ = seq.read_frame(0)

    # Sample the sequence before extracting either compact target.
    med_bg: Optional[np.ndarray] = None
    blocked_pixels: Optional[np.ndarray] = None
    static_centers: list[Tuple[float, float]] = []
    timestamp_regions = find_timestamp_regions(tracking_plane(arr0), raw_max) if mode == "planet" else []
    y_band: Optional[Tuple[int, int]] = None
    planet_guide: Optional[_PlanetGuide] = None

    if mode == "transit":
        n_sample = min(n_frames, 31)
        s_idx = np.linspace(0, n_frames - 1, n_sample, dtype=int)
        report(5, f"凌过模式：采样 {n_sample} 帧计算静态背景中值...")
        sample_stack = np.empty((n_sample, h, w), dtype=np.float64)
        for j, idx in enumerate(s_idx):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            arr = arr0 if idx == 0 else seq.read_frame(int(idx))[0]
            sample_stack[j] = tracking_plane(arr)
        med_bg = np.median(sample_stack, axis=0)
        del sample_stack
        timestamp_regions = find_timestamp_regions(med_bg, raw_max)
        sky_med = float(np.median(med_bg))
        sky_mad = float(np.median(np.abs(med_bg - sky_med)))
        thresh_static = max(10.0 * sky_mad, 0.004 * raw_max)
        raw_static = (med_bg - sky_med) > thresh_static
        for region in timestamp_regions:
            raw_static[region] = False
        if np.any(raw_static):
            # A single persistent hot pixel needs its own mask, but only spatially
            # coherent sources warrant an expanded mask around the entire object.
            padded = np.pad(raw_static, 1)
            neighbors = np.zeros((h, w), dtype=np.uint8)
            for dy in range(3):
                for dx in range(3):
                    neighbors += padded[dy:dy + h, dx:dx + w]
            extended = raw_static & (neighbors >= 5)
            blocked_pixels = raw_static | _dilate_mask(extended, radius=14)
            if np.any(extended):
                sy, sx = np.where(extended)
                static_centers.append((float(np.mean(sx)), float(np.mean(sy))))
                report(12, f"检测到静态天体（例如背景行星）于 ({static_centers[0][0]:.1f}, {static_centers[0][1]:.1f})，已建立自动掩膜")
    elif mode == "planet" and n_frames > 1 and min(h, w) >= 4:
        s_idx = np.linspace(0, n_frames - 1, min(n_frames, 15), dtype=int)
        sample_h, sample_w = h // 4, w // 4
        samples = np.empty((len(s_idx), sample_h, sample_w), dtype=np.float32)
        use_y_band = not is_native_full and seq.kind != "avi" and h > crop_h * 2 + 120
        sample_rows = []
        report(5, f"行星模式正在用 {len(s_idx)} 帧寻找位置持续的目标…")
        for j, idx in enumerate(s_idx):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            plane = tracking_plane(arr0 if idx == 0 else seq.read_frame(int(idx))[0])
            samples[j] = _bin_planet_signal(plane, timestamp_regions)
            if use_y_band:
                y, _ = brightest_binned_pixel(plane, timestamp_regions)
                sample_rows.append(y)
        radius = max(6, min(12, min(crop_h, crop_w) // 24))
        planet_guide = _planet_tracking_guide(samples, raw_max, radius)
        del samples
        if planet_guide is not None:
            rows, cols = planet_guide.rows, planet_guide.cols
            report(11, f"已锁定行星搜索区域（X {cols.start}–{cols.stop}，Y {rows.start}–{rows.stop}）")
            sample_rows = [rows.start, rows.stop]
        if use_y_band:
            margin = half_crop_y + 16 if planet_guide is not None else crop_h + 48
            yb0 = max(0, ((min(sample_rows) - margin) // 2) * 2)
            yb1 = min(h, ((max(sample_rows) + margin) // 2) * 2)
            if yb1 - yb0 < h - 40:
                y_band = (yb0, yb1)

    if timestamp_regions:
        report(13, f"已识别 {len(timestamp_regions)} 处画面时间码，并排除叠字区域")
        if blocked_pixels is None:
            blocked_pixels = np.zeros((h, w), dtype=bool)
        for region in timestamp_regions:
            blocked_pixels[region] = True
    crop_dtype = arr0.dtype
    del arr0

    storage_shape = (n_frames, 3, crop_h, crop_w) if rgb_input else (n_frames, crop_h, crop_w)
    n_bytes = math.prod(storage_shape) * crop_dtype.itemsize
    memmap_path: Optional[str] = None
    if n_bytes > _CROP_MEMMAP_THRESHOLD:
        tmp_f = tempfile.NamedTemporaryFile(prefix="astrodrizzle_", suffix=".mmap", delete=False)
        memmap_path = tmp_f.name
        cleanup.callback(Path(memmap_path).unlink, missing_ok=True)
        tmp_f.close()
        storage = np.memmap(memmap_path, dtype=crop_dtype, mode="w+", shape=storage_shape)
        cleanup.callback(storage._mmap.close)
    else:
        storage = np.empty(storage_shape, dtype=crop_dtype)
    rgb_crops = storage if rgb_input else None
    crops = storage[:, 1] if rgb_input else storage
    rgb_bg_vals = np.zeros((n_frames, 3), dtype=np.float64) if rgb_input else None

    def save_crop(k: int, frame: np.ndarray, top: int, left: int) -> np.ndarray:
        pixels = frame[top : top + crop_h, left : left + crop_w]
        if rgb_crops is not None:
            rgb_crops[k] = np.moveaxis(pixels, -1, 0)
            return crops[k]
        crops[k] = pixels
        return pixels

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
    static_masks = np.ones((n_frames, crop_h, crop_w), dtype=bool) if blocked_pixels is not None else None
    planet_masks = [None] * n_frames if planet_guide is not None and static_masks is None else None

    def locate(signal: np.ndarray, y_offset: int) -> tuple[int, int]:
        if planet_guide is None:
            return brightest_binned_pixel(signal, timestamp_regions, y_offset=y_offset)
        return _locate_planet(signal, y_offset, planet_guide, timestamp_regions)

    def process_one(k: int) -> None:
        if cancel_flag and cancel_flag():
            return
        if y_band is not None:
            frame, ts = seq.read_frame(k, y_band_td=y_band)
            y_off = y_band[0]
            bh = frame.shape[0]
        else:
            frame, ts = seq.read_frame(k)
            y_off = 0
            bh = h

        if ts is not None:
            timestamps[k] = ts

        arr_f = tracking_plane(frame).astype(np.float64)
        if mode == "transit" and med_bg is not None:
            det = arr_f - med_bg
            for region in timestamp_regions:
                det[region] = 0.0
        else:
            det = arr_f

        gy_p, gx_p = locate(det, y_off)
        ly = gy_p - y_off

        # Fallback to full frame if planet drifted near y_band border
        if y_band is not None and (ly < half_crop_y + 12 or ly > bh - half_crop_y - 12):
            frame, ts = seq.read_frame(k)
            y_off = 0
            det = tracking_plane(frame).astype(np.float64)
            gy_p, gx_p = locate(det, 0)

        if mode == "transit":
            cx_seed, cy_seed = _transit_center(det, gx_p, gy_p, crop_w, crop_h)
        else:
            cx_seed, cy_seed = float(gx_p), float(gy_p)
        cx_near, cy_near = int(round(cx_seed)), int(round(cy_seed))
        if is_native_full:
            x0, y0 = 0, 0
        else:
            x0 = ((cx_near - half_crop_x) // 2) * 2
            y0 = ((cy_near - half_crop_y) // 2) * 2
            x0 = max(0, min(((w_even - crop_w) // 2) * 2, x0))
            y0 = max(0, min(((h_even - crop_h) // 2) * 2, y0))
            x0 = (x0 // 2) * 2
            y0 = (y0 // 2) * 2

        crop = save_crop(k, frame, y0 - y_off, x0)
        origins[k, 0] = x0
        origins[k, 1] = y0

        det_crop = det[y0 - y_off : y0 - y_off + crop_h, x0 : x0 + crop_w]
        sm_crop = None
        if static_masks is not None and blocked_pixels is not None:
            sm_crop = ~blocked_pixels[y0 : y0 + crop_h, x0 : x0 + crop_w]
        if planet_guide is not None:
            py = gy_p - y_off
            peak = float(det[py:py + 2, gx_p:gx_p + 2].mean())
            intruder = _planet_intruder_mask(crop, peak) if peak > 0.0 else None
            if intruder is not None:
                sm_crop = ~intruder if sm_crop is None else sm_crop & ~intruder
                if planet_masks is not None:
                    planet_masks[k] = sm_crop
        if static_masks is not None and sm_crop is not None:
            static_masks[k] = sm_crop

        lcx = cx_near - x0
        lcy = cy_near - y0

        sr, sn, ln, bg = _compute_sharpness_and_bg(
            crop, lcy, lcx, is_color, bayer_pattern, sm_crop, raw_max, mode=mode
        )
        sharp_raw[k] = sr
        sharp_norm[k] = sn
        lap_norm[k] = ln
        bg_vals[k] = bg
        if rgb_bg_vals is not None:
            rgb_bg_vals[k] = np.median(rgb_crops[k][:, _outer_sky_mask(crop.shape, sm_crop)], axis=1)

        mean_bg = float(np.mean(bg))
        if mode == "transit":
            sig_patch = det_crop
        else:
            sig_patch = crop.astype(np.float64) - mean_bg
            if sm_crop is not None:
                sig_patch[~sm_crop] = 0.0

        # Centroid and flux in 64x64 box around peak
        cy0, cy1 = max(0, lcy - 32), min(crop_h, lcy + 32)
        cx0, cx1 = max(0, lcx - 32), min(crop_w, lcx + 32)
        p_box = sig_patch[cy0:cy1, cx0:cx1]
        if raw_max <= 300:
            noise_floor = max(0.008 * raw_max, 3.0 * min(1.0, raw_max / 255.0))
        else:
            noise_floor = max(0.0015 * raw_max, 25.0)
        w_box = np.maximum(p_box - noise_floor, 0.0)
        fl = float(w_box.sum())
        pk = float(p_box.max())
        fluxes[k] = fl
        peaks[k] = pk
        if mode == "transit":
            centroids[k] = (cx_seed, cy_seed)
        elif fl > 0.0:
            yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
            centroids[k, 0] = x0 + float((w_box * xx).sum() / fl)
            centroids[k, 1] = y0 + float((w_box * yy).sum() / fl)
        else:
            centroids[k, 0] = float(gx_p)
            centroids[k, 1] = float(gy_p)

        # Edge-clipping detection in transit mode (skip outer clamp false-positives when native full frame edges are empty)
        if mode == "transit" and fl <= 0.0:
            included[k] = False
            exclude_reasons[k] = "无目标/过暗"
        elif mode == "transit" and not is_native_full:
            edge_thresh = max(0.05 * pk, 0.01 * raw_max)
            clipped = False
            if y0 == 0 and np.max(det_crop[:2, :]) > edge_thresh:
                clipped = True
            elif y0 + crop_h >= h - 1 and np.max(det_crop[-2:, :]) > edge_thresh:
                clipped = True
            elif x0 == 0 and np.max(det_crop[:, :2]) > edge_thresh:
                clipped = True
            elif x0 + crop_w >= w - 1 and np.max(det_crop[:, -2:]) > edge_thresh:
                clipped = True
            if clipped:
                included[k] = False
                exclude_reasons[k] = "画面边缘截断"
        elif mode == "transit" and is_native_full:
            edge_thresh = max(0.05 * pk, 0.01 * raw_max)
            if (
                np.max(det_crop[:2, :]) > edge_thresh
                or np.max(det_crop[-2:, :]) > edge_thresh
                or np.max(det_crop[:, :2]) > edge_thresh
                or np.max(det_crop[:, -2:]) > edge_thresh
            ):
                included[k] = False
                exclude_reasons[k] = "画面边缘截断"

    if mode == "lunar":
        # Sequential anchor-chained FFT surface drift tracking (handles large untracked Moon drift)
        report(8, "月面模式：启动全画幅连续地貌漂移追踪...")
        step_bin = 4 if max(h_even, w_even) > 1024 else 2
        anc_img: Optional[np.ndarray] = None
        anc_dx = 0.0
        anc_dy = 0.0

        def _bin_lum(arr_f: np.ndarray) -> np.ndarray:
            b2 = (
                arr_f[0:h_even:2, 0:w_even:2]
                + arr_f[0:h_even:2, 1:w_even:2]
                + arr_f[1:h_even:2, 0:w_even:2]
                + arr_f[1:h_even:2, 1:w_even:2]
            ) * 0.25
            if step_bin == 4:
                bh2, bw2 = (b2.shape[0] // 2) * 2, (b2.shape[1] // 2) * 2
                b2 = (
                    b2[0:bh2:2, 0:bw2:2]
                    + b2[0:bh2:2, 1:bw2:2]
                    + b2[1:bh2:2, 0:bw2:2]
                    + b2[1:bh2:2, 1:bw2:2]
                ) * 0.25
            return b2

        step_rep = max(1, n_frames // 25)
        for k in range(n_frames):
            if cancel_flag and cancel_flag():
                raise InterruptedError("已取消")
            frame, ts = seq.read_frame(k)
            if ts is not None:
                timestamps[k] = ts
            arr_f = tracking_plane(frame).astype(np.float64)
            cur_bin = _bin_lum(arr_f)
            if anc_img is None:
                anc_img = cur_bin
                cur_dx = 0.0
                cur_dy = 0.0
            else:
                rdx, rdy = _phase_corr_2d(anc_img, cur_bin)
                cur_dx = anc_dx + rdx * step_bin
                cur_dy = anc_dy + rdy * step_bin
                if (rdx * rdx + rdy * rdy) ** 0.5 > 0.20 * min(cur_bin.shape[0], cur_bin.shape[1]):
                    anc_img = cur_bin
                    anc_dx, anc_dy = cur_dx, cur_dy

            cx_g = w_even / 2.0 + cur_dx
            cy_g = h_even / 2.0 + cur_dy
            centroids[k, 0] = cx_g
            centroids[k, 1] = cy_g

            if is_native_full:
                x0, y0 = 0, 0
            else:
                des_x0 = int(round((cx_g - half_crop_x) / 2.0)) * 2
                des_y0 = int(round((cy_g - half_crop_y) / 2.0)) * 2
                x0 = max(0, min(((w_even - crop_w) // 2) * 2, des_x0))
                y0 = max(0, min(((h_even - crop_h) // 2) * 2, des_y0))
                if (
                    cx_g < half_crop_x * 0.5
                    or cx_g > w_even - half_crop_x * 0.5
                    or cy_g < half_crop_y * 0.5
                    or cy_g > h_even - half_crop_y * 0.5
                    or abs(x0 - des_x0) > crop_w // 4
                    or abs(y0 - des_y0) > crop_h // 4
                ):
                    included[k] = False
                    exclude_reasons[k] = "目标漂出画面"

            crop = save_crop(k, frame, y0, x0)
            origins[k, 0] = x0
            origins[k, 1] = y0

            sr, sn, ln, bg = _compute_sharpness_and_bg(
                crop, crop_h // 2, crop_w // 2, is_color, bayer_pattern, None, raw_max, mode="lunar"
            )
            sharp_raw[k] = sr
            sharp_norm[k] = sn
            lap_norm[k] = ln
            bg_vals[k] = bg
            fluxes[k] = float(np.mean(crop))
            peaks[k] = float(np.max(crop))

            if (k + 1) % step_rep == 0 or (k + 1) == n_frames:
                report(12 + int(80 * (k + 1) / n_frames), f"月面提取与追踪 {k + 1} / {n_frames} 帧...")
    else:
        # Parallel extraction using ThreadPool (NumPy releases GIL + fast parallel disk read)
        # AVI frames share a decoder and are fastest when requested in order.
        n_workers = 1 if seq.kind == "avi" else min(8, os.cpu_count() or 4)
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

    if planet_masks is not None and any(mask is not None for mask in planet_masks):
        static_masks = np.ones((n_frames, crop_h, crop_w), dtype=bool)
        for k, mask in enumerate(planet_masks):
            if mask is not None:
                static_masks[k] = mask

    if seq.kind == "ser" and seq.ser_info is not None:
        timestamps = seq.get_ser_timestamps()
    else:
        timestamps = _relative_capture_times(timestamps)

    n_inc = int(included.sum())
    report(95, f"提取完成：共 {n_frames} 帧，有效 {n_inc} 帧")
    return ExtractedDataset(
        source_path=seq.source_path,
        mode=mode,
        is_color=is_color,
        bayer_pattern=bayer_pattern,
        crop_size=crop_size_out,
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
        crop_h=crop_h,
        crop_w=crop_w,
        _memmap_path=memmap_path,
        rgb_crops=rgb_crops,
        rgb_bg_vals=rgb_bg_vals,
    )
