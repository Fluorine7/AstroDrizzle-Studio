"""Measure lunar chromatic displacement directly on the four CFA sublattices."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .extractor import ExtractedDataset
from .io_formats import bayer_channel_slices


def _patch_shift(reference: np.ndarray, moving: np.ndarray, initial_xy: np.ndarray) -> np.ndarray | None:
    """Fit a subpixel translation with free offset and gain on band-pass texture."""
    margin = 7
    h, w = reference.shape
    target = reference[margin:-margin, margin:-margin]
    sigma = float(target.std())
    if sigma <= 1e-12:
        return None
    target = (target - target.mean()) / sigma
    dx, dy = initial_xy
    for _ in range(16):
        if max(abs(dx), abs(dy)) > margin - 2:
            return None
        ix, iy = int(np.floor(dx)), int(np.floor(dy))
        fx, fy = dx - ix, dy - iy
        x0, x1, y0, y1 = margin + ix, w - margin + ix, margin + iy, h - margin + iy
        a, b = moving[y0:y1, x0:x1], moving[y0:y1, x0 + 1:x1 + 1]
        c, d = moving[y0 + 1:y1 + 1, x0:x1], moving[y0 + 1:y1 + 1, x0 + 1:x1 + 1]
        samples = (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d)
        sigma = float(samples.std())
        if sigma <= 1e-12:
            return None
        normalized = (samples - samples.mean()) / sigma
        gx = (1 - fy) * (b - a) + fy * (d - c)
        gy = (1 - fx) * (c - a) + fx * (d - b)
        # The Jacobian of the normalized samples also removes fitted gain and offset.
        gx = (gx - gx.mean() - normalized * np.mean(normalized * gx)) / sigma
        gy = (gy - gy.mean() - normalized * np.mean(normalized * gy)) / sigma
        xy = float(np.mean(gx * gy))
        normal = np.array([[np.mean(gx**2), xy], [xy, np.mean(gy**2)]])
        if np.linalg.det(normal) <= 1e-8:
            return None
        residual = target - normalized
        step = np.linalg.solve(normal, [np.mean(gx * residual), np.mean(gy * residual)])
        if np.linalg.norm(step) < 0.004:
            return np.array([dx, dy]) if np.mean(target * normalized) >= 0.94 else None
        dx, dy = np.array([dx, dy]) + np.clip(step, -1.5, 1.5)
    return None


def _channel_patch_shift(planes: np.ndarray, sites_xy: np.ndarray, channel: int) -> np.ndarray | None:
    estimates = []
    for green in (1, 2):
        site_delta = sites_xy[channel] - sites_xy[green]
        shift = _patch_shift(planes[..., green], planes[..., channel], -0.5 * site_delta)
        if shift is None:
            return None
        estimates.append(2.0 * shift + site_delta)
    # Two independent green lattices should agree after restoring their sensor coordinates.
    if np.linalg.norm(estimates[0] - estimates[1]) > 0.18:
        return None
    return 0.5 * (estimates[0] + estimates[1])


def _fit_magnification(positions: np.ndarray, displacements: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit d(p) = shift + (magnification - 1) * p in native sensor pixels."""
    translation = np.median(displacements, axis=0)
    if len(positions) < 6 or np.ptp(positions, axis=0).min() < 32:
        return translation, 1.0

    # Fit spatial samples, rejecting whole offsets inconsistent with an isotropic fit.
    for attempt in range(2):
        center = positions.mean(axis=0)
        xy = positions - center
        mean_shift = displacements.mean(axis=0)
        energy = np.sum(xy**2, axis=0)
        products = np.sum(xy * (displacements - mean_shift), axis=0)
        slope = float(products.sum() / energy.sum())
        residual = displacements - mean_shift - slope * xy
        if attempt == 0:
            error = np.linalg.norm(residual, axis=1)
            median = np.median(error)
            good = error <= median + max(0.025, 4 * np.median(np.abs(error - median)))
            positions, displacements = positions[good], displacements[good]
            if len(positions) < 6 or np.ptp(positions, axis=0).min() < 32:
                return translation, 1.0

    noise = max(0.0075, float(np.sqrt(np.sum(residual**2) / (2 * len(xy) - 3))))
    significance = 3.0 * noise / np.sqrt(energy.sum())
    axis_disagreement = abs(float(np.diff(products / energy)[0]))
    axis_uncertainty = 3.0 * noise * np.sqrt(np.sum(1.0 / energy))
    if not significance < abs(slope) <= 0.01 or axis_disagreement > axis_uncertainty:
        return translation, 1.0
    return mean_shift - slope * center, 1.0 + slope


def estimate_bayer_chromatic_alignment(
    dataset: ExtractedDataset, pattern: str, cancel_flag: Callable[[], bool] | None = None,
) -> tuple[dict[int, tuple[float, float]], tuple[float, float, float]]:
    """Measure R/B translation and forward magnification relative to G, about sensor center."""
    offsets = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    scales = [1.0, 1.0, 1.0]
    h, w = dataset.crop_h // 2, dataset.crop_w // 2
    side = min(64, h, w)
    if side < 24:
        return offsets, (1.0, 1.0, 1.0)

    def starts(length: int) -> np.ndarray:
        count = min(9, 1 + int(np.ceil((length - side) / (side * 0.7))))
        return np.rint(np.linspace(0, length - side, count)).astype(np.intp)

    tiles = [(y, x) for y in starts(h) for x in starts(w)]
    slices = bayer_channel_slices(pattern)
    sites = [slices[name] for name in ("R", "G1", "G2", "B")]
    sites_xy = np.array(sites)[:, ::-1]
    pad = 8
    padded = side + 2 * pad
    freq_sq = np.fft.fftfreq(padded)[:, None]**2 + np.fft.rfftfreq(padded)[None, :]**2
    band = np.exp(-2 * np.pi**2 * 1.35**2 * freq_sq) - np.exp(-2 * np.pi**2 * 5.5**2 * freq_sq)
    samples: tuple[list[list[np.ndarray]], list[list[np.ndarray]]] = (
        [[] for _ in tiles], [[] for _ in tiles],
    )
    included = np.flatnonzero(dataset.included)
    frames = included[np.linspace(0, included.size - 1, min(11, included.size), dtype=np.intp)]
    sensor_center = 0.5 * np.array([dataset.sensor_width, dataset.sensor_height])
    for k in frames:
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        frame = dataset.crops[k]
        peak = float(np.percentile(frame[::16, ::16], 95))
        min_texture = max(1e-7 * dataset.raw_max, 0.008 * peak)
        for tile, (y, x) in enumerate(tiles):
            mosaic = frame[2 * y:2 * (y + side), 2 * x:2 * (x + side)]
            planes = np.stack([mosaic[dy::2, dx::2] for dy, dx in sites], axis=-1).astype(np.float32)
            padded_planes = np.pad(planes, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            spectrum = np.fft.rfft2(padded_planes, axes=(0, 1)) * band[..., None]
            texture = np.fft.irfft2(spectrum, s=(padded, padded), axes=(0, 1))[pad:-pad, pad:-pad]
            if float(texture[..., 1:3].std()) < min_texture:
                continue
            center = np.array([2 * x + side - 0.5, 2 * y + side - 0.5]) + dataset.origins[k] - sensor_center
            for per_tile, channel in zip(samples, (0, 3)):
                shift = _channel_patch_shift(texture, sites_xy, channel)
                if shift is not None:
                    per_tile[tile].append(np.r_[center, shift])

    for channel, per_tile in zip((0, 2), samples):
        # One robust vote per region keeps repeated observations of a feature from dominating the slope.
        regions = np.array([np.median(patch, axis=0) for patch in per_tile if patch])
        if regions.size:
            shift, scales[channel] = _fit_magnification(regions[:, :2], regions[:, 2:])
            offsets[channel] = (2.0 * float(shift[0]), 2.0 * float(shift[1]))
    return offsets, (scales[0], 1.0, scales[2])
