import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from PyQt6.QtCore import QEventLoop, QPoint, QPointF, Qt, QThread, QTimer
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractItemView, QApplication, QFileDialog, QMessageBox

from core.derotation import DerotationEstimate, estimate_field_rotation
from core.drizzle import (
    KernelRecommendation, _blend_transit_detail, _measure_empirical_fwhm, recommend_drizzle_params,
    recommend_keep_pct, recommend_lunar_drizzle_params, run_drizzle,
)
from core.extractor import ExtractedDataset
from core.io_formats import (
    EXPORT_FILTERS, FrameSequence, NoFitsFramesError, apply_display_stretch, bayer_channel_slices,
    export_source_stem, resolve_export_target, write_fits_float32,
)
from core.lunar_sampling import build_lunar_sampling_plan
from core.registration import AlignmentResult, LunarAPData, align_and_score
from ui.main_window import MainWindow


def make_dataset(frames, mode="planet", timestamps=None):
    frames = np.asarray(frames)
    n, height, width = frames.shape
    return ExtractedDataset(
        source_path="synthetic",
        mode=mode,
        is_color=False,
        bayer_pattern="RGGB",
        crop_size=max(height, width),
        raw_max=1.0,
        frame_names=[str(k) for k in range(n)],
        crops=frames,
        origins=np.zeros((n, 2), dtype=int),
        centroids=np.tile([width / 2, height / 2], (n, 1)),
        timestamps_sec=np.arange(n) / 30 if timestamps is None else timestamps,
        fluxes=frames.mean(axis=(1, 2)),
        peaks=frames.max(axis=(1, 2)),
        sharp_raw=np.ones(n),
        sharp_norm=np.ones(n),
        lap_norm=np.ones(n),
        included=np.ones(n, dtype=bool),
        exclude_reasons=[""] * n,
        bg_vals=np.zeros((n, 1)),
        static_masks=None,
        static_centers=[],
        sensor_width=width,
        sensor_height=height,
    )


def fixed_alignment(dataset, lunar_ap=None):
    n = len(dataset.crops)
    return AlignmentResult(
        shifts_xy=dataset.centroids.copy(),
        alphas=np.ones(n),
        q_sharp=np.ones(n),
        nrmse=np.zeros(n),
        quality_score=np.linspace(-2, 2, n),
        rgb_offsets_2x={c: (0.0, 0.0) for c in range(3)},
        reference_model=np.zeros((1, 1, 1)),
        lunar_ap=lunar_ap,
    )


def synthetic_chromatic_bayer():
    rng = np.random.default_rng(415)
    height, width = 256, 320
    sensor_size = np.array([524, 408])
    site_slices = bayer_channel_slices("GRBG")
    scales = (1.0034, 1.0, 1.0)
    offsets = np.array([[0.54, -0.26], [0.0, 0.0], [-0.38, 0.32]])
    waves = rng.uniform(-0.30, 0.30, size=(14, 2))
    phases = rng.uniform(-np.pi, np.pi, size=len(waves))
    origins = np.array([[30, 24], [44, 30], [38, 28], [40, 26]])
    yy, xx = np.mgrid[:height, :width]
    frames = []
    for origin in origins:
        frame = np.empty((height, width), dtype=np.float32)
        for name, channel in (("R", 0), ("G1", 1), ("G2", 1), ("B", 2)):
            sy, sx = site_slices[name]
            window = np.s_[sy::2, sx::2]
            gx = (xx[window] + origin[0] - sensor_size[0] / 2 - offsets[channel, 0]) / scales[channel]
            gy = (yy[window] + origin[1] - sensor_size[1] / 2 - offsets[channel, 1]) / scales[channel]
            details = sum(np.sin(fx * gx + fy * gy + phase) for (fx, fy), phase in zip(waves, phases))
            frame[window] = (0.44 + 0.023 * details) * (1.11, 1.0, 0.81)[channel]
        frames.append(frame)
    dataset = make_dataset(frames, "lunar")
    dataset.is_color = True
    dataset.bayer_pattern = "GRBG"
    dataset.bg_vals = np.zeros((len(frames), 4))
    dataset.origins = origins
    dataset.sensor_width, dataset.sensor_height = sensor_size
    return dataset, scales, offsets


def single_ap(n, valid=True):
    return LunarAPData(
        ap_centers=np.array([[32.0, 32.0]]),
        ap_size=48,
        ap_shifts=np.zeros((1, n, 2)),
        ap_quality=np.arange(1, 2 * n, 2, dtype=float)[None, :],
        ap_valid=np.full((1, n), valid),
        ref_frame_idx=0,
        has_texture=np.array([True]),
    )


def rebuild(dataset, alignment, selected=None, **kwargs):
    if selected is None:
        selected = np.arange(len(dataset.crops))
    return run_drizzle(
        dataset, alignment, selected, dataset.is_color, dataset.bayer_pattern,
        scale=1.0, out_hw=(dataset.crop_h, dataset.crop_w), use_flux_norm=False, **kwargs,
    )


def blurred_limb(sigma):
    y, x = np.mgrid[:160, :192]
    distance = 55 - np.hypot(x - 96.4, y - 79.2)
    erf = np.fromiter(map(math.erf, (distance / (math.sqrt(2) * sigma)).flat), dtype=float)
    return 0.03 + 0.36 * (1 + erf.reshape(distance.shape))


def two_ap_phase_fixture():
    dataset = make_dataset(np.full((32, 128, 224), 0.4, dtype=np.float32), "lunar")
    dataset.is_color = True
    dataset.bg_vals = np.zeros((32, 4))
    offsets = np.array([-1.0, -0.5, 0.0, 0.5])
    dataset.centroids[:16] += np.column_stack((np.repeat(offsets, 4), np.tile(offsets, 4)))
    lower, higher = np.full(16, 0.95), np.ones(16)
    ap = LunarAPData(
        ap_centers=np.array([[48.0, 64.0], [176.0, 64.0]]),
        ap_size=48,
        ap_shifts=np.zeros((2, 32, 2)),
        ap_quality=np.array([np.r_[higher, lower], np.r_[lower, higher]]),
        ap_valid=np.ones((2, 32), dtype=bool),
        ref_frame_idx=0,
        has_texture=np.ones(2, dtype=bool),
    )
    return dataset, fixed_alignment(dataset, ap)


def rotating_bayer_fixture(rate):
    size, frames = 192, 40
    timestamps = np.linspace(0, 120, frames)
    dataset = make_dataset(np.full((frames, size, size), 0.4, dtype=np.float32), "lunar", timestamps)
    dataset.is_color = True
    dataset.bg_vals = np.zeros((frames, 4))
    ap = single_ap(frames)
    ap.ap_size = 128
    ap.ap_centers[:] = size / 2
    alignment = fixed_alignment(dataset, ap)
    angle = np.deg2rad(-rate * (timestamps - timestamps.mean()) / 60)
    c, s = np.cos(angle), np.sin(angle)
    # Keep the CFA phase fixed at a point away from the AP center as the field rotates.
    px, py = 39.0, 51.0
    alignment.shifts_xy += np.column_stack((px - c * px - s * py, py + s * px - c * py))
    return dataset, alignment


class TestReconstruction(unittest.TestCase):
    def test_transit_alignment_recovers_large_errors_in_the_extraction_center(self):
        yy, xx = np.mgrid[:192, :192]
        motion = np.array([[-17.4, 13.5], [0.0, 0.0], [25.6, -11.1], [8.7, 15.2]])
        seed_error = np.array([[21.0, -19.0], [-13.0, 14.0], [-24.0, 14.0], [11.0, -18.0]])
        images = []
        for dx, dy in motion:
            x, y = xx - 96 - dx, yy - 96 - dy
            body = 0.72 * np.exp(-(x / 5)**2 - (y / 32)**2)
            top = 0.42 * np.exp(-((x - 6) / 22)**2 - ((y + 33) / 5)**2)
            middle = 0.54 * np.exp(-((x + 13) / 17)**2 - ((y - 5) / 6)**2)
            bottom = 0.38 * np.exp(-((x - 13) / 15)**2 - ((y - 27) / 4)**2)
            images.append((body + top + middle + bottom).astype(np.float32))
        dataset = make_dataset(images, "transit")
        dataset.centroids += motion + seed_error
        alignment = align_and_score(dataset, False, "RGGB")
        measured = alignment.shifts_xy - alignment.shifts_xy[1]
        np.testing.assert_allclose(measured, motion, atol=0.5)

    def test_transit_alignment_preserves_subpixel_motion_with_variable_glow(self):
        yy, xx = np.mgrid[:128, :128]
        motion = np.array([[-2.2, 1.7], [0.45, -0.2], [3.3, 1.18], [-0.7, -2.4],
                           [2.03, 2.75], [1.7, -0.3], [-0.63, 0.96], [-1.2, -0.18]])
        glow_centers = [(-14, 11), (7, -4), (14, -2), (-6, -12), (13, 11), (0, -16), (-5, 10), (1, 8)]
        exposures = np.linspace(0.65, 1.35, len(motion))
        rng = np.random.default_rng(64)
        images = []
        for (dx, dy), (gx, gy), exposure in zip(motion, glow_centers, exposures):
            x, y = xx - 64 - dx, yy - 64 - dy
            body = 1.2 * np.exp(-(x / 2.3)**2 - (y / 21)**2)
            top = 0.60 * np.exp(-((x - 6) / 14)**2 - ((y + 21) / 2.7)**2)
            middle = 0.44 * np.exp(-((x + 4) / 12)**2 - ((y - 4) / 3.5)**2)
            bottom = 0.31 * np.exp(-((x - 7) / 12)**2 - ((y - 22) / 2.4)**2)
            glow = 0.20 * np.exp(-((x - gx) / 18)**2 - ((y - gy) / 21)**2)
            noise = rng.normal(0, 0.008, x.shape)
            images.append(np.clip(exposure * (body + top + middle + bottom) + glow + 0.08 + noise, 0, 1))
        frames = np.rint(255 * np.array(images)).astype(np.uint8)
        frames[:, ::2, ::2] = np.rint(0.84 * frames[:, ::2, ::2])
        frames[:, 1::2, 1::2] = np.rint(0.67 * frames[:, 1::2, 1::2])
        dataset = make_dataset(frames, "transit")
        dataset.raw_max = 255.0
        dataset.is_color = True
        dataset.bg_vals = np.tile([17, 20, 20, 13], (len(frames), 1))
        dataset.fluxes = np.maximum(frames.astype(float) - 17, 0).sum(axis=(1, 2))
        dataset.centroids += motion

        alignment = align_and_score(dataset, True, "RGGB")

        offsets = alignment.shifts_xy - motion
        error = offsets - np.median(offsets, axis=0)
        self.assertLess(float(np.linalg.norm(error, axis=1).max()), 0.12)

    def test_transit_keeps_measured_detail_without_changing_sampling_coverage(self):
        yy, xx = np.mgrid[:128, :128] - 64
        body = 0.58 * np.exp(-((xx + 2) / 3)**2 - (yy / 25)**2)
        crossbar = 0.62 * np.exp(-((xx + 1) / 21)**2 - ((yy - 5) / 1.6)**2)
        panel = 0.50 * np.exp(-((xx - 8) / 12)**2 - ((yy + 20) / 2.2)**2)
        spectrum = np.fft.rfft2(body + crossbar + panel)
        fy, fx = np.fft.fftfreq(128)[:, None], np.fft.rfftfreq(128)[None, :]
        psfs = [0.65, 0.72, 0.78, 2.2, 2.8, 3.2, 3.8, 4.1, 4.4]
        offsets = np.array([[0.2, 0.7], [0.6, -0.4], [-0.7, 1.3], [0.1, 0.1], [0.9, 0.7],
                            [0.8, -0.9], [-0.9, -0.5], [-0.6, -1.2], [-1.2, 0.7]])
        frames = []
        for sigma, (dx, dy) in zip(psfs, offsets):
            blur = np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
            phase = np.exp(-2j * np.pi * (dx * fx + dy * fy))
            image = np.fft.irfft2(spectrum * blur * phase, s=(128, 128), axes=(-2, -1))
            frames.append(np.rint(12 + 225 * np.maximum(image, 0)).astype(np.uint8))
        dataset = make_dataset(frames, "transit")
        dataset.is_color = True
        dataset.raw_max = 255.0
        dataset.bg_vals = np.full((len(frames), 4), 12.0)
        dataset.fluxes = np.maximum(dataset.crops.astype(float) - 12, 0).sum(axis=(1, 2))
        dataset.centroids += offsets
        dataset.lap_norm = np.linspace(1, 10, len(frames))
        alignment = align_and_score(dataset, True, "RGGB")
        self.assertEqual(set(np.argsort(alignment.quality_score)[-3:]), {0, 1, 2})

        for angle in (0.0, 11.0):
            with self.subTest(angle=angle):
                options = dict(scale=2.0, out_size=256, param=0.60, epoch_offset_deg=angle)
                args = (dataset, alignment, np.arange(len(frames)), True, "RGGB")
                baseline = run_drizzle(*args, **options)
                detail = run_drizzle(*args, **options, preserve_transit_detail=True)
                self.assertEqual(detail.transit_detail_frames, 6)
                self.assertEqual(detail.used_frames, len(frames))
                self.assertEqual(detail.keep_pct, 100)
                np.testing.assert_array_equal(detail.weight_map, baseline.weight_map)
                reference = baseline.image_0to1[64:192, 64:192, 1]
                result = detail.image_0to1[64:192, 64:192, 1]
                self.assertGreater(float(np.linalg.norm(np.diff(result, axis=0))),
                                   1.15 * float(np.linalg.norm(np.diff(reference, axis=0))))

    def test_transit_detail_preserves_flat_panel_noise_with_independent_shot_noise(self):
        rng = np.random.default_rng(69)
        yy, xx = np.mgrid[:128, :128]
        panel = 0.67 * ((xx >= 34) & (xx < 94) & (yy >= 29) & (yy < 99))
        panel += 0.21 * ((xx >= 29) & (xx < 100) & (yy >= 108) & (yy < 113))
        freqs = np.fft.fftfreq(128)[:, None]**2 + np.fft.rfftfreq(128)[None, :]**2
        spectrum = np.fft.rfft2(panel)

        def exposure(sigma, count):
            blurred = np.fft.irfft2(spectrum * np.exp(-2 * np.pi**2 * sigma**2 * freqs),
                                     s=panel.shape, axes=(-2, -1))
            photons = 2600 * count
            return rng.poisson(photons * (np.maximum(blurred, 0.0) + 0.018)) / photons - 0.018

        base = exposure(2.65, 15)
        anchor = exposure(0.72, 1)
        support = exposure(0.72, 5)
        anchor[56:61, 52:57] += 0.08  # A bright speck present in just one exposure.
        weights = np.broadcast_to(np.array([1.0, 5.0])[:, None, None], (2, *panel.shape))
        numerator = np.stack([anchor, support]) * weights
        result = base[None].copy()
        self.assertTrue(_blend_transit_detail(result, numerator, weights, scale=2.0, raw_max=1.0))

        interior = np.s_[40:88, 44:85]
        np.testing.assert_array_equal(result[0][interior], base[interior])
        edge = np.s_[17:43, 49:80]
        base_slope = np.diff(base[edge].mean(axis=1)).max()
        detail_slope = np.diff(result[0][edge].mean(axis=1)).max()
        self.assertGreater(detail_slope, 1.2 * base_slope)

    def test_transit_bayer_correction_reduces_color_mottling_without_softening_green(self):
        yy, xx = np.mgrid[:72, :96]
        offsets = [(dx, dy) for dx in (0, 0.5, 1.0, 1.5) for dy in (0, 0.5, 1.0, 1.5)]
        sites = bayer_channel_slices("RGGB")
        frames = []
        for dx, dy in offsets:
            x, y = xx - dx, yy - dy
            body = (x >= 12) & (x < 84) & (y >= 16) & (y < 56)
            green = body * (0.4 + 0.06 * np.cos(2 * np.pi * x / 6.5))
            mottle = 0.14 * np.cos(2 * np.pi * y / 3.8)
            rgb = (green * (np.where(x < 48, 1.2, 0.8) + mottle), green,
                   green * (np.where(x < 48, 0.85, 1.15) + mottle))
            frame = np.zeros_like(green, dtype=np.float32)
            for name, channel in (("R", 0), ("G1", 1), ("G2", 1), ("B", 2)):
                row, col = sites[name]
                frame[row::2, col::2] = rgb[channel][row::2, col::2]
            frames.append(frame)
        dataset = make_dataset(frames, "transit")
        dataset.is_color = True
        dataset.bg_vals = np.zeros((len(frames), 4))
        dataset.centroids += offsets
        args = (dataset, fixed_alignment(dataset), np.arange(len(frames)), True, "RGGB")
        options = dict(scale=2.0, out_hw=(144, 192), param=0.45)
        raw = run_drizzle(*args, **options, use_rgb_align=False)
        default_linear = run_drizzle(*args, **options, use_rgb_align=True)
        np.testing.assert_array_equal(default_linear.image_0to1, raw.image_0to1)
        corrected = run_drizzle(*args, **options, use_rgb_align=True, smooth_transit_chroma=True)

        np.testing.assert_array_equal(corrected.weight_map, raw.weight_map)
        np.testing.assert_array_equal(corrected.image_0to1[..., 1], raw.image_0to1[..., 1])
        np.testing.assert_array_equal(corrected.image_0to1[:16], raw.image_0to1[:16])
        for region, expected in ((np.s_[48:96, 40:80], (1.2, 0.85)), (np.s_[48:96, 112:152], (0.8, 1.15))):
            before, after = (result.image_0to1[region] for result in (raw, corrected))
            before_ratios = before[..., (0, 2)] / before[..., [1]]
            after_ratios = after[..., (0, 2)] / after[..., [1]]
            self.assertTrue(np.all(after_ratios.std(axis=(0, 1)) < 0.6 * before_ratios.std(axis=(0, 1))))
            np.testing.assert_allclose(after_ratios.mean(axis=(0, 1)), expected, atol=0.02, rtol=0.0)

    def test_lunar_cfa_alignment_estimates_translation_and_magnification(self):
        dataset, scales, offsets = synthetic_chromatic_bayer()
        alignment = align_and_score(dataset, True, dataset.bayer_pattern)
        np.testing.assert_allclose(alignment.rgb_scales, scales, atol=0.0001, rtol=0.0)
        self.assertEqual(alignment.rgb_scales[2], 1.0)
        shifts = [alignment.rgb_offsets_2x[channel] for channel in range(3)]
        np.testing.assert_allclose(shifts, 2.0 * offsets, atol=0.04, rtol=0.0)

    def test_chromatic_projection_inverts_the_sensor_transform_before_rotation(self):
        dataset = make_dataset(np.zeros((1, 64, 64), dtype=np.float32), "lunar")
        dataset.is_color = True
        dataset.sensor_width, dataset.sensor_height = 224, 190
        dataset.origins[0] = (94, 38)
        dataset.centroids[0] += dataset.origins[0]
        sensor_center = np.array([112, 95])
        points = {0: (34, 20), 2: (49, 43)}
        for x, y in points.values():
            dataset.crops[0, y, x] = 1.0
        alignment = fixed_alignment(dataset, single_ap(1))
        alignment.rgb_scales = (1.006, 1.0, 0.994)
        alignment.rgb_offsets_2x.update({0: (1.2, -0.5), 2: (-0.9, 0.6)})
        yy, xx = np.mgrid[:128, :128]
        for angle, enabled in ((0.0, True), (17.0, True), (17.0, False)):
            with self.subTest(angle=angle, rgb_alignment=enabled):
                result = run_drizzle(
                    dataset, alignment, np.array([0]), True, "RGGB", scale=2.0, out_size=128,
                    param=0.55, epoch_offset_deg=angle, use_rgb_align=enabled,
                )
                cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                rotation = np.array([[cos, -sin], [sin, cos]])
                for channel, point in points.items():
                    magnification = alignment.rgb_scales[channel] if enabled else 1.0
                    shift = 0.5 * np.array(alignment.rgb_offsets_2x[channel]) if enabled else np.zeros(2)
                    sensor_point = np.array(point) + dataset.origins[0]
                    p = sensor_center + (sensor_point - sensor_center - shift) / magnification
                    ox, oy = 64 + 2.0 * (rotation @ (p - dataset.centroids[0]))
                    sigma = 2.0 * 0.55 / magnification
                    dx, dy = xx - ox, yy - oy
                    expected = np.exp(-0.5 * (dx**2 + dy**2) / sigma**2)
                    expected[(np.abs(dx) > 2.5 * sigma) | (np.abs(dy) > 2.5 * sigma)] = 0.0
                    actual = result.image_0to1[..., channel] * result.weight_map[..., channel]
                    np.testing.assert_allclose(actual / actual.max(), expected / expected.max(), atol=2e-6)

    def test_rotated_quality_weighting_preserves_a_constant_image(self):
        for mode in ("planet", "lunar"):
            with self.subTest(mode=mode):
                dataset = make_dataset(np.full((3, 64, 64), 0.4), mode)
                alignment = fixed_alignment(dataset, single_ap(3) if mode == "lunar" else None)
                result = rebuild(dataset, alignment, epoch_offset_deg=5, use_quality_weights=True)
                covered = result.weight_map > 1e-12
                self.assertTrue(covered.any())
                np.testing.assert_allclose(result.image_0to1[covered], 0.4, atol=1e-6)

    def test_rotated_square_uses_exact_pixel_overlap(self):
        dataset = make_dataset(np.ones((1, 64, 64)))
        dataset.static_masks = np.zeros(dataset.crops.shape, dtype=bool)
        dataset.static_masks[0, 32, 32] = True
        result = rebuild(dataset, fixed_alignment(dataset), kernel="square", param=1.0, epoch_offset_deg=45)
        self.assertAlmostEqual(float(result.weight_map.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(result.weight_map[32, 32]), 2 * math.sqrt(2) - 2, places=6)
        self.assertAlmostEqual(float(result.weight_map[32, 33]), (1 / math.sqrt(2) - 0.5)**2, places=6)

    def test_rotated_lunar_square_preserves_ap_weight_away_from_canvas_edges(self):
        dataset = make_dataset(np.full((1, 64, 64), 0.4), "lunar")
        ap = single_ap(1)
        ap.ap_size = 32
        alignment = fixed_alignment(dataset, ap)
        direct = rebuild(dataset, alignment, kernel="square", param=0.85)
        rotated = rebuild(dataset, alignment, kernel="square", param=0.85, epoch_offset_deg=-28)
        self.assertAlmostEqual(float(rotated.weight_map.sum()), float(direct.weight_map.sum()), delta=1e-4)
        cover = rotated.weight_map > 1e-12
        np.testing.assert_allclose(rotated.image_0to1[cover], 0.4, atol=1e-6)

    def test_gaussian_support_matches_at_near_zero_rotation(self):
        for mode in ("planet", "lunar"):
            with self.subTest(mode=mode):
                dataset = make_dataset(np.ones((1, 64, 64)), mode)
                ap = single_ap(1) if mode == "lunar" else None
                if ap is None:
                    dataset.static_masks = np.zeros(dataset.crops.shape, dtype=bool)
                    dataset.static_masks[0, 32, 32] = True
                alignment = fixed_alignment(dataset, ap)
                direct = rebuild(dataset, alignment, kernel="gaussian", param=0.45)
                rotated = rebuild(dataset, alignment, kernel="gaussian", param=0.45, epoch_offset_deg=0.0002)
                np.testing.assert_allclose(rotated.weight_map, direct.weight_map, atol=1e-4)

    def test_lunar_rotation_recovers_known_rate(self):
        timestamps = np.linspace(0, 60, 24)
        y, x = np.mgrid[:128, :128].astype(float) - 64
        frames = []
        for angle in np.deg2rad(3 * timestamps / 60):
            c, s = np.cos(angle), np.sin(angle)
            u, v = c * x + s * y, -s * x + c * y
            frames.append(
                0.52 * np.exp(-((u - 24)**2 + (v - 12)**2) / 72)
                + 0.72 * np.exp(-((u + 19)**2 / 36 + (v - 16)**2 / 49) / 2)
                + 0.31 * np.exp(-((u + 11)**2 / 49 + (v + 17)**2 / 25) / 2)
            )
        dataset = make_dataset(frames, "lunar", timestamps)
        alignment = align_and_score(dataset, False, "RGGB")
        estimate = estimate_field_rotation(dataset, alignment, False, "RGGB")
        self.assertAlmostEqual(estimate.rate_deg_per_min, 3.0, delta=0.12)

    def test_lunar_rotation_falls_back_to_inner_texture_when_overlap_is_small(self):
        y, x = np.mgrid[:256, :256] - 128
        valid_early = np.hypot(x, y) < 8
        early = np.where(valid_early, np.exp(-((x - 4)**2 + (y - 2)**2) / 6)
                         + 0.65 * np.exp(-((x + 4)**2 + (y + 1)**2) / 7), 0)
        late = early + 0.60 * np.exp(-((x - 25)**2 + (y - 9)**2) / 20)
        dataset = make_dataset(np.zeros((20, 64, 64)), "lunar", np.linspace(0, 60, 20))
        alignment = fixed_alignment(dataset, single_ap(20))
        with patch("core.derotation._lunar_rotation_stack",
                   side_effect=[(early, valid_early), (late, np.ones_like(valid_early))]):
            estimate = estimate_field_rotation(dataset, alignment, False, "RGGB")
        self.assertTrue(estimate.usable, estimate.method)
        self.assertAlmostEqual(estimate.rate_deg_per_min, 0.0, delta=0.05)

    def test_lunar_failed_local_match_keeps_its_global_alignment(self):
        rng = np.random.default_rng(24)
        y, x = np.mgrid[:64, :64]
        terrain = 120 + 30 * np.sin(x / 2) + 15 * np.cos(y / 3) + 12 * rng.normal(size=(64, 64))
        dataset = make_dataset([terrain, np.roll(terrain, 2, axis=1), np.zeros_like(terrain)], "lunar")
        dataset.lap_norm = np.array([10.0, 8.0, 0.0])
        alignment = align_and_score(dataset, False, "RGGB", ap_size=32)
        ap = alignment.lunar_ap
        self.assertTrue(np.any(ap.has_texture & ap.ap_valid[:, 2]))
        self.assertGreater(np.abs(ap.ap_shifts[:, :2]).max(), 1e-5)
        np.testing.assert_array_equal(ap.ap_shifts[:, 2], 0)

    def test_disk_backed_lunar_ap_batches_match_in_memory_registration(self):
        rng = np.random.default_rng(902)
        y, x = np.mgrid[:96, :112]
        terrain = 1400 + 260 * np.cos(x / 3.3 + y / 6.7) + 130 * np.sin(y / 3.8)
        count = 139
        motion = [(k % 7 - 3 + (17 if k < 8 else 0), k % 5 - 2) for k in range(count)]
        frames = np.array([
            np.roll(terrain, (dy, dx), axis=(0, 1)) + rng.integers(0, 9, size=terrain.shape)
            for dx, dy in motion
        ], dtype=np.uint16)
        dataset = make_dataset(frames, "lunar")
        dataset.is_color = True
        dataset.bayer_pattern = "BGGR"
        dataset.raw_max = 4095
        dataset.centroids += motion
        dataset.included[::43] = False
        expected = align_and_score(dataset, True, "BGGR", ap_size=32)

        with tempfile.TemporaryDirectory() as temp_dir:
            mapped = np.memmap(Path(temp_dir) / "crops.bin", mode="w+", dtype=frames.dtype, shape=frames.shape)
            try:
                mapped[:] = frames
                dataset.crops = mapped
                actual = align_and_score(dataset, True, "BGGR", ap_size=32)
                np.testing.assert_array_equal(mapped, frames)
            finally:
                dataset.crops = frames
                mapped._mmap.close()

        self.assertGreater(np.max(np.abs(expected.lunar_ap.ap_shifts)), 0)
        np.testing.assert_allclose(actual.shifts_xy, expected.shifts_xy, rtol=0.0, atol=1e-12)
        for key in ("alphas", "q_sharp", "nrmse", "quality_score", "aligned_frames"):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key), err_msg=key)
        for key in ("ap_centers", "ap_shifts", "ap_quality", "ap_valid", "has_texture", "is_sky"):
            np.testing.assert_array_equal(getattr(actual.lunar_ap, key), getattr(expected.lunar_ap, key), err_msg=key)
        self.assertEqual(actual.rgb_offsets_2x, expected.rgb_offsets_2x)
        self.assertEqual(actual.rgb_scales, expected.rgb_scales)

    def test_stationary_lunar_mosaic_covers_sensor_edges(self):
        y, x = np.mgrid[:128, :160]
        terrain = 0.43 + 0.11 * np.cos(x / 5.1) + 0.07 * np.sin((x + y) / 7.3)
        dataset = make_dataset(np.repeat(terrain[None], 5, axis=0), "lunar")
        for ap_size in (0, 128):
            with self.subTest(ap_size=ap_size):
                alignment = align_and_score(dataset, False, "RGGB", ap_size=ap_size)
                result = rebuild(dataset, alignment, kernel="square", param=1.0)
                self.assertTrue(np.all(result.weight_map > 0))
                np.testing.assert_allclose(result.image_0to1, terrain, atol=1e-6)

    def test_lunar_subset_is_respected_and_empty_coverage_fails(self):
        dataset = make_dataset(np.broadcast_to(np.array([0.2, 0.7])[:, None, None], (2, 64, 64)), "lunar")
        result = rebuild(dataset, fixed_alignment(dataset, single_ap(2)), selected=[0])
        np.testing.assert_allclose(result.image_0to1[result.weight_map > 0], 0.2, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "覆盖"):
            rebuild(dataset, fixed_alignment(dataset, single_ap(2, valid=False)))

    def test_partial_bayer_ap_keeps_cfa_phase_with_and_without_rotation(self):
        pattern = "GBRG"
        levels = (0.61, 0.39, 0.23)
        samples = np.empty((64, 64))
        slices = bayer_channel_slices(pattern)
        for channel, level in zip(("R", "G1", "G2", "B"), (levels[0], levels[1], levels[1], levels[2])):
            y, x = slices[channel]
            samples[y::2, x::2] = level
        dataset = make_dataset(np.repeat(samples[None], 2, axis=0), "lunar")
        dataset.is_color = True
        dataset.bayer_pattern = pattern
        dataset.origins[:] = [[16, 22], [18, 24]]
        dataset.centroids += dataset.origins
        alignment = fixed_alignment(dataset, single_ap(2))
        alignment.lunar_ap.ap_size = 64
        alignment.shifts_xy += [[-4.2, 6.1], [3.3, -5.4]]
        for angle in (0, 5):
            with self.subTest(angle=angle):
                result = rebuild(dataset, alignment, epoch_offset_deg=angle, kernel="gaussian", param=0.6)
                self.assertEqual(result.used_frames, 2)
                for channel, level in enumerate(levels):
                    supported = result.weight_map[:, :, channel] > 1e-12
                    self.assertGreater(int(supported.sum()), 1000)
                    np.testing.assert_allclose(result.image_0to1[:, :, channel][supported], level, atol=1e-6)

    def test_lunar_esf_recovers_two_distinct_widths_at_2x(self):
        for sigma in (1.8, 2.7):
            with self.subTest(sigma=sigma):
                width, method, detail = _measure_empirical_fwhm(blurred_limb(sigma), False, 2.0, "gaussian", 0.70)
                self.assertEqual(method, "edge_esf")
                self.assertIn("LSF", detail)
                self.assertAlmostEqual(width, 2.35482 * sigma, delta=0.25)

    def test_psf_reports_a_distinct_floor_when_the_limb_is_too_narrow(self):
        width, method, _ = _measure_empirical_fwhm(blurred_limb(0.8), False, 2.0, "gaussian", 0.70)
        self.assertEqual(method, "theoretical")
        self.assertAlmostEqual(width, 2.35482 * math.hypot(2 / math.sqrt(12), 1.4), places=5)

    def test_psf_ignores_a_false_limb_at_the_coverage_boundary(self):
        image = blurred_limb(2.7)
        coverage = image > 0.4
        _, method, _ = _measure_empirical_fwhm(
            image, False, 2.0, "gaussian", 0.70, coverage, prefer_limb=True
        )
        self.assertEqual(method, "theoretical")

    def test_lunar_kernel_can_be_narrower_with_sufficient_phase_coverage(self):
        phases = np.array([-0.42, -0.14, 0.14, 0.42])
        shifts = np.column_stack((np.repeat(phases, 4), np.tile(phases, 4)))
        indices = np.arange(len(shifts))
        regular = recommend_drizzle_params(shifts, indices, True, scale=2.0)
        lunar = recommend_drizzle_params(shifts, indices, True, scale=2.0, prefer_sharpness=True)
        self.assertEqual(regular.param, 0.70)
        self.assertEqual(lunar.param, 0.55)
        self.assertGreaterEqual(lunar.min_rel_weight, 0.50)
        self.assertLessEqual(lunar.est_cv, 0.30)

    def test_transit_gaussian_narrows_only_with_sufficient_effective_coverage(self):
        shifts = np.random.default_rng(5).uniform(0, 2, size=(26, 2))
        regular = recommend_drizzle_params(shifts, np.arange(26), True)
        transit = recommend_drizzle_params(shifts, np.arange(26), True, prefer_transit_sharpness=True)
        fewer_frames = recommend_drizzle_params(shifts, np.arange(15), True, prefer_transit_sharpness=True)

        self.assertEqual(regular.param, 0.50)
        self.assertEqual(transit.param, 0.45)
        self.assertIn("最低等效覆盖", transit.reason)
        self.assertEqual(fewer_frames.param, 0.60)

    def test_small_n_well_spread_bayer_guards_against_single_frame_grid(self):
        phases = np.array([0.25, 0.75, 1.25, 1.75])
        shifts = np.column_stack((np.repeat(phases, 4), np.tile(phases, 4)))[:15]
        indices = np.arange(15)

        bayer_rec = recommend_drizzle_params(
            shifts, indices, is_color=True, scale=2.0, prefer_transit_sharpness=True
        )
        self.assertEqual(bayer_rec.param, 0.55)
        self.assertIn("单帧权重占比", bayer_rec.reason)

        mono_rec = recommend_drizzle_params(
            shifts * 0.5, indices, is_color=False, scale=2.0, prefer_transit_sharpness=True
        )
        self.assertEqual(mono_rec.param, 0.30)

    def test_lunar_ap_selection_uses_complementary_phases_at_the_same_keep_count(self):
        dataset, alignment = two_ap_phase_fixture()
        indices = np.arange(len(dataset.crops))
        plan = build_lunar_sampling_plan(dataset, alignment, indices, True, "RGGB", 2.0, 0.5)
        for ap in plan.aps:
            self.assertEqual(len(ap.indices), 16)
            for phases in ap.phases_xy:
                self.assertEqual(len(np.unique(phases, axis=0)), 16)

        rec = recommend_lunar_drizzle_params(plan, "gaussian")
        self.assertAlmostEqual(rec.param, 0.35)
        self.assertIn("2 个 AP", rec.reason)
        result = run_drizzle(
            dataset, alignment, indices, True, "RGGB", scale=2.0, out_hw=(256, 448),
            kernel=rec.kernel, param=rec.param, keep_frac=0.5, lunar_plan=plan,
        )
        self.assertEqual(result.keep_pct, 50)
        self.assertTrue(np.all(result.weight_map[104:152, 328:376, :] > 0))

    def test_lunar_phase_gain_preserves_sharpness_cutoff_and_exclusion(self):
        dataset, alignment = two_ap_phase_fixture()
        alignment.lunar_ap.ap_quality[1, :16] = 0.5
        dataset.included[0] = False
        indices = np.arange(len(dataset.crops))
        plan = build_lunar_sampling_plan(dataset, alignment, indices, True, "RGGB", 2.0, 0.5)
        self.assertFalse(any(0 in ap.indices for ap in plan.aps))
        self.assertTrue(np.all(plan.aps[1].indices >= 16))
        rec = recommend_lunar_drizzle_params(plan, "gaussian")
        global_rec = recommend_drizzle_params(alignment.shifts_xy, np.arange(1, 16), True, 2.0)
        self.assertGreater(rec.param, global_rec.param)

    def test_rotated_lunar_kernel_checks_real_bayer_coverage(self):
        cases = (("square", 1.0, 1.0), ("gaussian", 1.0, 1.0), ("gaussian", 5.0, 1.0),
                 ("gaussian", 0.0, 1.006), ("gaussian", 5.0, 1.006))
        for kernel, rate, magnification in cases:
            with self.subTest(kernel=kernel, rate=rate, magnification=magnification):
                dataset, alignment = rotating_bayer_fixture(rate)
                alignment.rgb_scales = (magnification, 1.0, 2.0 - magnification)
                indices = np.flatnonzero(dataset.included)
                plan = build_lunar_sampling_plan(
                    dataset, alignment, indices, True, "RGGB", 2.0, derot_rate_deg_per_min=rate,
                )
                rec = recommend_lunar_drizzle_params(plan, kernel)
                if rate == 0.0:
                    self.assertIn("色差校正后 AP 内区覆盖通过", rec.reason)
                result = run_drizzle(
                    dataset, alignment, indices, True, "RGGB", scale=2.0, out_size=384,
                    kernel=rec.kernel, param=rec.param, lunar_plan=plan, derot_rate_deg_per_min=rate,
                )
                holes = (result.weight_map[88:296, 88:296, [0, 2]] <= 1e-12).any()
                if kernel == "gaussian":
                    self.assertFalse(holes)
                if holes:
                    self.assertIn("检出空洞", rec.reason)
                    self.assertNotIn("无空洞", rec.reason)

    def test_bayer_sky_keeps_the_requested_frame_budget_inside_and_at_sensor_edge(self):
        dataset, alignment = two_ap_phase_fixture()
        alignment.lunar_ap.ap_centers[:] = ((112, 64), (24, 64))
        alignment.lunar_ap.is_sky = np.ones(2, dtype=bool)
        plan = build_lunar_sampling_plan(dataset, alignment, np.arange(32), True, "RGGB", 2.0, .5)
        self.assertEqual(plan.aps[0].indices.size, 16)
        self.assertEqual(plan.aps[1].indices.size, 16)

    def test_recommendation_excludes_aps_outside_output(self):
        dataset, alignment = two_ap_phase_fixture()
        alignment.lunar_ap.ap_centers[:] = ((112, 64), (24, 64))
        alignment.lunar_ap.ap_quality[1, :16] = 0.5
        indices = np.flatnonzero(dataset.included)
        plan = build_lunar_sampling_plan(dataset, alignment, indices, True, "RGGB", 2.0, .5)
        full = recommend_lunar_drizzle_params(plan)
        cropped = recommend_lunar_drizzle_params(plan, out_hw=(64, 64))
        self.assertGreater(full.param, cropped.param)
        self.assertEqual(cropped.param, 0.35)
        result = run_drizzle(
            dataset, alignment, indices, True, "RGGB", scale=2.0, out_size=64,
            param=cropped.param, keep_frac=.5, lunar_plan=plan,
        )
        self.assertTrue(np.all(result.weight_map > 1e-12))

    def test_lunar_sky_aps_are_invariant_to_a_camera_pedestal(self):
        y, x = np.mgrid[:144, :176]
        disk = np.where(np.hypot(x - 88, y - 72) < 42, .36, .01)
        masks = []
        for pedestal in (0.0, 0.44):
            dataset = make_dataset(np.repeat((disk + pedestal)[None, :, :], 4, axis=0), "lunar")
            masks.append(align_and_score(dataset, False, "RGGB", ap_size=32).lunar_ap.is_sky)
        self.assertTrue(masks[0].any())
        np.testing.assert_array_equal(*masks)

    def test_lunar_psf_rejects_an_internal_shadow(self):
        y, x = np.mgrid[:512, :512]
        radius = np.hypot(x - 256, y - 256)

        def step(distance, sigma):
            return .5 * (1 + np.fromiter(
                map(math.erf, (distance / (math.sqrt(2) * sigma)).flat), dtype=float,
            ).reshape(radius.shape))

        surface = step(176 - radius, 1.3)
        shadow = step(radius - 72, 3.0) * step(112 - radius, 3.0)
        clear = .03 + surface * (.24 + .62 * step(140 - radius, 8.0))
        shaded = .03 + (clear - .03) * (1 - shadow)
        clear_width, _, _ = _measure_empirical_fwhm(clear, False, 2.0, "gaussian", .5, prefer_limb=True)
        shadow_width, method, _ = _measure_empirical_fwhm(shaded, False, 2.0, "gaussian", .5, prefer_limb=True)
        self.assertEqual(method, "edge_esf")
        self.assertAlmostEqual(shadow_width, clear_width, delta=.15)

    def test_lunar_derotation_expands_past_initial_search_window(self):
        rate = 12.0
        timestamps = np.linspace(0, 60, 24)
        y, x = np.mgrid[:128, :128].astype(float) - 64
        frames = []
        for angle in np.deg2rad(rate * timestamps / 60):
            c, s = np.cos(angle), np.sin(angle)
            u, v = c * x + s * y, -s * x + c * y
            frames.append(.12 + .52 * np.exp(-((u - 24)**2 + (v - 12)**2) / 72)
                          + .72 * np.exp(-((u + 19)**2 / 36 + (v - 16)**2 / 49) / 2)
                          + .31 * np.exp(-((u + 11)**2 / 49 + (v + 17)**2 / 25) / 2))
        dataset = make_dataset(frames, "lunar", timestamps)
        alignment = fixed_alignment(dataset, single_ap(len(timestamps)))
        estimate = estimate_field_rotation(dataset, alignment, False, "RGGB")
        self.assertAlmostEqual(estimate.rate_deg_per_min, rate, delta=.15)

    def test_lunar_drizzle_rejects_a_stale_sampling_plan(self):
        frames = np.stack((np.full((64, 64), .2), np.full((64, 64), .8)))
        dataset = make_dataset(frames, "lunar")
        alignment = fixed_alignment(dataset, single_ap(2))
        full = np.arange(2)
        plan = build_lunar_sampling_plan(dataset, alignment, full, False, "RGGB", 1.0)
        dataset.included[1] = False
        current = np.flatnonzero(dataset.included)
        with self.assertRaises(ValueError):
            rebuild(dataset, alignment, current, lunar_plan=plan)
        fresh = rebuild(dataset, alignment, current)
        self.assertEqual(fresh.used_frames, 1)
        self.assertAlmostEqual(float(fresh.image_0to1[32, 32]), .2)

    def test_planet_alignment_keeps_bayer_exact_precision_with_off_axis_moon(self):
        from unittest.mock import patch
        yy, xx = np.mgrid[:128, :128].astype(float)
        sites = bayer_channel_slices("RGGB")
        rng = np.random.default_rng(77)
        motion = rng.uniform(-1.6, 1.6, size=(32, 2))
        frames = []
        for k, (dx, dy) in enumerate(motion):
            x, y = xx - 64 - dx, yy - 64 - dy
            r = np.hypot(x / 12.0, y / 11.0)
            disc = 0.72 * 0.5 * (1.0 - np.tanh((r - 1.0) * 6.0)) * (1.0 + 0.16 * np.cos(0.55 * y))
            ring = 0.52 * np.exp(-((np.hypot(x / 1.35, y / 0.5) - 17.0) / 1.8)**2)
            # Off-axis moon shifting differently to ensure planet mode isn't pulled by shared FFT bandpass
            mx, my = x - 44.0 + 0.25 * k, y + 36.0
            moon = 0.28 * np.exp(-(mx**2 + my**2) / 5.0)
            rgb = (0.95 * (disc + ring + moon), disc + ring + moon, 0.80 * (disc + ring + moon))
            raw = np.zeros_like(disc, dtype=np.float32)
            for name, ch in (("R", 0), ("G1", 1), ("G2", 1), ("B", 2)):
                ry, rx = sites[name]
                raw[ry::2, rx::2] = rgb[ch][ry::2, rx::2]
            raw = np.clip(raw + 0.02 + rng.normal(0, 0.002, raw.shape), 0, 1)
            frames.append(np.rint(65535 * raw).astype(np.uint16))
        dataset = make_dataset(frames, "planet")
        dataset.is_color = True
        dataset.raw_max = 65535.0
        dataset.bg_vals = np.full((len(frames), 4), 0.02 * 65535.0)
        dataset.fluxes = np.maximum(dataset.crops.astype(float) - 0.02 * 65535.0, 0).sum(axis=(1, 2))
        dataset.centroids += motion
        with patch("core.registration._refine_shared_target_structure") as mock_shared:
            alignment = align_and_score(dataset, True, "RGGB")
        mock_shared.assert_not_called()
        offsets = alignment.shifts_xy - motion
        err = offsets - np.median(offsets, axis=0)
        norms = np.linalg.norm(err, axis=1)
        self.assertLess(float(np.sqrt(np.mean(norms ** 2))), 0.06)
        self.assertLess(float(norms.max()), 0.16)

    def test_recommend_keep_pct_balances_sharpness_and_kernel_width(self):
        rng = np.random.default_rng(11)
        # 1. Small transit with one severe blurry outlier
        n_tr = 16
        ds_tr = make_dataset(np.zeros((n_tr, 64, 64), dtype=np.float32), "transit")
        q_tr = np.linspace(1.0, -0.4, n_tr)
        q_tr[-1] = -3.0
        al_tr = fixed_alignment(ds_tr, single_ap(n_tr))
        al_tr.lunar_ap = None
        al_tr.shifts_xy = rng.uniform(0, 2, size=(n_tr, 2))
        al_tr.quality_score = q_tr
        rec_tr = recommend_keep_pct(ds_tr, al_tr, is_color=True, bayer_pattern="RGGB", scale=2.0)
        self.assertEqual(rec_tr.est_frames, 15)
        self.assertEqual(rec_tr.keep_pct, 94)

        # 2. Larger planetary stack: drops blurry tail without forcing wide sigma
        n_pl = 200
        ds_pl = make_dataset(np.zeros((n_pl, 64, 64), dtype=np.float32), "planet")
        al_pl = fixed_alignment(ds_pl, single_ap(n_pl))
        al_pl.lunar_ap = None
        al_pl.shifts_xy = rng.uniform(0, 2, size=(n_pl, 2))
        al_pl.quality_score = np.linspace(1.8, -2.5, n_pl)
        rec_pl = recommend_keep_pct(ds_pl, al_pl, is_color=True, bayer_pattern="RGGB", scale=2.0)
        self.assertTrue(20 <= rec_pl.keep_pct <= 70)
        self.assertLessEqual(rec_pl.est_param, 0.40)

        # 3. Lunar multi-AP fixture
        ds_lu, al_lu = two_ap_phase_fixture()
        rec_lu = recommend_keep_pct(ds_lu, al_lu, is_color=True, bayer_pattern="RGGB", scale=2.0)
        self.assertTrue(5 <= rec_lu.keep_pct <= 100)
        self.assertIn("推荐保留", rec_lu.reason)

    def test_weighted_kernel_recommendation_limits_dominant_bayer_frame_in_projection(self):
        indices = np.arange(15)
        dataset = make_dataset(np.ones((len(indices), 64, 64), dtype=np.float32), "transit")
        dataset.is_color = True
        dataset.bg_vals = np.zeros((len(indices), 4))
        alignment = fixed_alignment(dataset)
        alignment.shifts_xy += np.random.default_rng(1).uniform(-1, 1, size=(len(indices), 2))
        alignment.quality_score = np.zeros(len(indices))
        alignment.quality_score[0] = 3.0
        equal = recommend_drizzle_params(alignment.shifts_xy, indices, True)
        weighted = recommend_drizzle_params(alignment.shifts_xy, indices, True, quality_scores=alignment.quality_score)

        def max_red_share(param):
            options = dict(param=param, scale=2.0, out_size=128)
            combined = run_drizzle(dataset, alignment, indices, True, "RGGB", use_quality_weights=True, **options)
            single = run_drizzle(dataset, alignment, indices[:1], True, "RGGB", **options)
            region = np.s_[32:96, 32:96, 0]
            return float(np.max(1.8 * single.weight_map[region] / combined.weight_map[region]))

        self.assertGreater(max_red_share(equal.param), 0.17)
        self.assertLessEqual(max_red_share(weighted.param), 0.17)

    def test_lunar_keep_counts_only_visible_ap_frames(self):
        n = 150
        dataset = make_dataset(np.zeros((n, 64, 64), dtype=np.uint8), "lunar")
        dataset.is_color = True
        ap = single_ap(n)
        ap.ap_valid[:, 20:] = False
        ap.ap_quality[:, :20] = np.linspace(1.5, 1.0, 20)
        ap.ap_quality[:, 20:] = 0
        alignment = fixed_alignment(dataset, ap)
        alignment.shifts_xy += np.random.default_rng(19).uniform(-1.0, 1.0, size=(n, 2))
        rec = recommend_keep_pct(dataset, alignment, True, "RGGB")
        plan = build_lunar_sampling_plan(dataset, alignment, np.arange(n), True, "RGGB", 2.0, rec.keep_pct / 100)
        self.assertEqual(rec.est_frames, len(plan.aps[0].indices))

        ap.ap_quality[:, 20:] = 1000
        self.assertEqual(recommend_keep_pct(dataset, alignment, True, "RGGB"), rec)

    def test_export_source_stem_and_resolve_target(self):
        self.assertEqual(export_source_stem("/Users/test/月亮.avi"), "月亮")
        self.assertEqual(export_source_stem("/Users/test/2026-12-02-1051_8-Saturn/"), "2026-12-02-1051_8-Saturn")
        self.assertEqual(export_source_stem(""), "AstroDrizzle")

        self.assertEqual(
            resolve_export_target("/tmp/out/moon_2.0x_linear.fit", EXPORT_FILTERS[2]),
            ("/tmp/out/moon_2.0x_linear.fit", "fits"),
        )
        self.assertEqual(
            resolve_export_target("/tmp/out/moon_custom", EXPORT_FILTERS[1]),
            ("/tmp/out/moon_custom.tif", "tiff"),
        )
        self.assertEqual(
            resolve_export_target("/tmp/out/moon_custom", EXPORT_FILTERS[2]),
            ("/tmp/out/moon_custom.png", "png"),
        )

    def test_recommend_keep_pct_lunar_flat_vs_steep_and_fast_without_coverage_stall(self):
        n = 150
        rng = np.random.default_rng(19)
        shifts = rng.uniform(0.0, 2.0, size=(n, 2))
        dataset = make_dataset(np.zeros((n, 64, 64), dtype=np.uint8), "lunar")
        dataset.is_color = True
        dataset.raw_max = 255.0
        dataset.sensor_width = 728
        dataset.sensor_height = 512

        lunar_flat = LunarAPData(
            ap_centers=np.array([[32.0, 32.0]]),
            ap_size=48,
            ap_shifts=np.zeros((1, n, 2)),
            ap_quality=np.linspace(1.3, -0.9, n)[None, :],
            ap_valid=np.ones((1, n), dtype=bool),
            ref_frame_idx=0,
            has_texture=np.array([True]),
        )
        al_flat = AlignmentResult(
            shifts_xy=shifts, alphas=np.ones(n), q_sharp=np.linspace(1.3, -0.9, n),
            nrmse=np.zeros(n), quality_score=np.linspace(1.3, -0.9, n),
            rgb_offsets_2x={0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)},
            reference_model=np.zeros((32, 32, 3)), lunar_ap=lunar_flat,
            rgb_scales=(1.004, 1.0, 0.996),
        )
        with patch("core.drizzle._transformed_ap_has_holes") as mock_holes:
            flat_rec1 = recommend_keep_pct(dataset, al_flat, True, "GRBG", scale=2.0)
            flat_rec2 = recommend_keep_pct(dataset, al_flat, True, "GRBG", scale=2.0)
        mock_holes.assert_not_called()
        self.assertEqual(flat_rec1, flat_rec2)
        self.assertTrue(40 <= flat_rec1.keep_pct <= 60, msg=str(flat_rec1))

        # Steep seeing-collapse curve: top 25% sharp, rest significantly softer
        q_steep = np.concatenate([np.linspace(2.2, 0.8, 36), np.linspace(0.3, -1.0, n - 36)])
        lunar_steep = LunarAPData(
            ap_centers=np.array([[32.0, 32.0]]),
            ap_size=48,
            ap_shifts=np.zeros((1, n, 2)),
            ap_quality=q_steep[None, :],
            ap_valid=np.ones((1, n), dtype=bool),
            ref_frame_idx=0,
            has_texture=np.array([True]),
        )
        al_steep = AlignmentResult(
            shifts_xy=shifts, alphas=np.ones(n), q_sharp=q_steep,
            nrmse=np.zeros(n), quality_score=q_steep,
            rgb_offsets_2x={0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)},
            reference_model=np.zeros((32, 32, 3)), lunar_ap=lunar_steep,
            rgb_scales=(1.004, 1.0, 0.996),
        )
        steep_rec = recommend_keep_pct(dataset, al_steep, True, "GRBG", scale=2.0)
        self.assertLess(steep_rec.keep_pct, flat_rec1.keep_pct)
        self.assertLessEqual(steep_rec.keep_pct, 35, msg=str(steep_rec))

        def stub_lunar_rec(plan, preferred_kernel=None, **_kwargs):
            n_ap_keep = len(plan.aps[0].indices)
            return KernelRecommendation(
                "gaussian",
                0.35 if n_ap_keep <= 25 else 0.40,
                0.28 if n_ap_keep <= 25 else 0.25,
                0.04 if n_ap_keep <= 25 else 0.35,
                "stub",
            )

        with patch("core.drizzle.recommend_lunar_drizzle_params", side_effect=stub_lunar_rec):
            hijack_guarded = recommend_keep_pct(dataset, al_flat, True, "GRBG", scale=2.0)
        self.assertTrue(40 <= hijack_guarded.keep_pct <= 60, msg=str(hijack_guarded))

    def test_display_stretch_none_preserves_raw_linear_level(self):
        img = np.full((32, 32, 3), 0.25, dtype=np.float32)
        raw_u8 = apply_display_stretch(img, is_color=True, stretch_mode="none")
        lin_u8 = apply_display_stretch(img, is_color=True, stretch_mode="linear")
        self.assertLessEqual(abs(int(raw_u8[16, 16, 1]) - 64), 1)
        self.assertEqual(int(lin_u8[16, 16, 1]), 255)


class TestReconstructionWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.warning = self.enterContext(patch.object(QMessageBox, "warning"))

    def finish_workers(self):
        if self.window._active_worker is not None:
            loop, poll, timeout = QEventLoop(), QTimer(), QTimer()

            def check():
                if self.window._active_worker is None:
                    loop.quit()

            poll.timeout.connect(check)
            timeout.timeout.connect(loop.quit)
            poll.start(5)
            timeout.start(5000)
            loop.exec()
            poll.stop()
            timeout.stop()
        self.assertIsNone(self.window._active_worker)
        self.warning.assert_not_called()

    def test_exported_fits_are_skipped_and_png_suggestion_does_not_say_linear(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "Moon"
            source.mkdir()
            frame = np.full((32, 32), 0.25, dtype=np.float32)
            raw_files = [f"raw_{k}.fit" for k in range(2)]
            for name in raw_files:
                write_fits_float32(str(source / name), frame, False)
            self.window.load_source(str(source))
            dataset = make_dataset(np.stack([frame, frame]), "transit")
            dataset.source_path = str(source)
            self.window.dataset = dataset

            for color in (True, False):
                dataset.is_color = color
                dataset.bg_vals = np.zeros((2, 4 if color else 1))
                self.window.drizzle_res = run_drizzle(
                    dataset, fixed_alignment(dataset), np.arange(2), color, "RGGB", param=0.60, out_size=64,
                )

                def use_suggested_path(_window, _title, path, _filters, _selected):
                    return path, EXPORT_FILTERS[0]

                with patch.object(QFileDialog, "getSaveFileName", side_effect=use_suggested_path), \
                     patch.object(QMessageBox, "information"):
                    self.window._on_export()
                (output,) = source.glob("Moon*.fit")
                output.rename(source / ("aaa_rgb.fit" if color else "zzz_mono.fit"))
                reopened = FrameSequence(str(source))
                self.assertEqual(reopened.frame_names, raw_files)
                np.testing.assert_array_equal(reopened.read_frame(0)[0], frame)

            def save_as_png(_window, _title, path, _filters, _selected):
                self.assertNotIn("_linear", Path(path).name)
                return path + ".png", EXPORT_FILTERS[2]

            with patch.object(QFileDialog, "getSaveFileName", side_effect=save_as_png), \
                 patch.object(QMessageBox, "information"):
                self.window._on_export()
            (png,) = source.glob("*.png")
            with Image.open(png) as preview:
                self.assertEqual(preview.format, "PNG")
            for name in raw_files:
                (source / name).unlink()
            with self.assertRaises(NoFitsFramesError):
                FrameSequence(str(source))

    def test_failed_export_preserves_existing_file_and_cleans_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(np.full((2, 32, 32), 0.25, dtype=np.float32))
            dataset.source_path = directory
            self.window.dataset = dataset
            self.window.drizzle_res = rebuild(dataset, fixed_alignment(dataset))

            def partial_write(path, *args, **kwargs):
                Path(path).write_bytes(b"partial file")
                raise OSError("write failed")

            for ext, fmt, writer in (
                (".fit", EXPORT_FILTERS[0], "write_fits_float32"),
                (".tif", EXPORT_FILTERS[1], "write_tiff_uint16"),
                (".png", EXPORT_FILTERS[2], "save_preview_png"),
            ):
                with self.subTest(ext=ext):
                    path = Path(directory) / f"existing{ext}"
                    path.write_bytes(b"original result")
                    self.warning.reset_mock()
                    with (
                        patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), fmt)),
                        patch(f"ui.main_window.{writer}", side_effect=partial_write),
                    ):
                        self.window._on_export()
                    self.warning.assert_called_once()
                    self.assertIn("write failed", self.warning.call_args.args[-1])
                    self.assertEqual(path.read_bytes(), b"original result")
                    self.assertFalse(list(Path(directory).glob(".astrodrizzle-*")))

    def test_sensor_changes_invalidate_extraction_and_alignment(self):
        window = self.window
        for is_color, combo_name, value in ((False, "cb_cam_mode", True), (True, "cb_bayer", "BGGR")):
            with self.subTest(is_color=is_color):
                window.cb_cam_mode.setCurrentIndex(window.cb_cam_mode.findData(is_color))
                window.cb_bayer.setCurrentIndex(window.cb_bayer.findData("RGGB"))
                dataset = make_dataset(np.full((2, 32, 32), 0.25, dtype=np.float32))
                dataset.is_color = is_color
                dataset.bg_vals = np.zeros((2, 4 if is_color else 1))
                window.dataset = dataset
                window.align_res = fixed_alignment(dataset)
                window.drizzle_res = rebuild(dataset, window.align_res)

                combo = getattr(window, combo_name)
                combo.setCurrentIndex(combo.findData(value))
                self.assertIsNone(window.dataset)
                self.assertIsNone(window.align_res)
                self.assertIsNone(window.drizzle_res)
                self.assertFalse(window.btn_align.isEnabled())
                self.assertFalse(window.btn_export.isEnabled())

    def test_restoring_an_unaligned_frame_requires_new_alignment(self):
        y, x = np.mgrid[:32, :32]
        frame = 0.02 + 0.6 * np.exp(-((x - 15)**2 + (y - 16)**2) / 18)
        dataset = make_dataset([frame, frame, frame])
        dataset.included[2] = False
        alignment = align_and_score(dataset, False, "RGGB")
        self.window.cb_cam_mode.setCurrentIndex(self.window.cb_cam_mode.findData(False))
        self.window.dataset, self.window.align_res = dataset, alignment
        self.window.drizzle_res = rebuild(dataset, alignment, [0, 1])
        self.window._on_restore_all_frames()
        self.assertIsNone(self.window.align_res)
        self.assertIsNone(self.window.drizzle_res)
        self.assertIs(self.window.dataset, dataset)
        self.assertFalse(self.window.btn_drizzle.isEnabled())
        with self.assertRaisesRegex(ValueError, "尚未配准"):
            rebuild(dataset, alignment)
        with self.assertRaisesRegex(ValueError, "尚未配准"):
            estimate_field_rotation(dataset, alignment, False, "RGGB")

    def test_cancel_after_worker_finishes_discards_result_and_pending_recommendation(self):
        window = self.window
        window.cb_target_mode.setCurrentIndex(window.cb_target_mode.findData("lunar"))
        window.dataset, window.align_res = two_ap_phase_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pending.mmap"
            pending = make_dataset(np.zeros((2, 16, 16), dtype=np.float32))
            pending.crops = np.memmap(path, dtype=np.float32, mode="w+", shape=pending.crops.shape)
            pending._memmap_path = str(path)
            self.addCleanup(pending.close)
            publish = Mock()
            window._start_worker(lambda **_: pending, publish, "测试", discard_result=ExtractedDataset.close)
            worker = window._active_worker
            self.assertFalse(window.cb_cam_mode.isEnabled())
            self.assertFalse(window.cb_bayer.isEnabled())
            self.assertTrue(worker.wait(2000))
            window._schedule_lunar_kernel()
            self.assertTrue(window._lunar_kernel_timer.isActive())

            window._on_cancel_worker()
            window._schedule_lunar_kernel()
            self.finish_workers()
            self.assertFalse(window._lunar_kernel_timer.isActive())
            self.assertFalse(path.exists())
            publish.assert_not_called()

    def test_frame_table_x_toggles_selected_frame_and_busy_status_click_does_nothing(self):
        window = self.window
        window.cb_cam_mode.setCurrentIndex(window.cb_cam_mode.findData(False))
        window.dataset = make_dataset(np.full((3, 32, 32), 0.25, dtype=np.float32))
        window._populate_frame_table()
        window._rebuild_play_list(keep_current=False)
        window.tabs.setCurrentWidget(window.table_frames)
        window.show()
        window.activateWindow()
        window.table_frames.setCurrentCell(1, 0)
        window.table_frames.setFocus()
        self.app.processEvents()
        self.assertEqual(window.table_frames.editTriggers(), QAbstractItemView.EditTrigger.NoEditTriggers)
        QTest.keyClick(window.table_frames, Qt.Key.Key_X)
        self.assertFalse(window.dataset.included[1])
        self.assertEqual(window.table_frames.item(1, 0).text(), "2")

        frame_before = window._current_frame_idx
        window._start_worker(lambda **_: None, lambda _: None, "测试")
        window._on_table_clicked(2, 4)
        self.assertEqual(window._current_frame_idx, frame_before)
        self.assertTrue(window.dataset.included[2])
        self.finish_workers()

    def test_disabling_derotation_discards_a_late_rate_estimate(self):
        window = self.window
        window.cb_derot_mode.setCurrentIndex(window.cb_derot_mode.findData("auto"))
        window.dataset = make_dataset(np.full((2, 32, 32), 0.25, dtype=np.float32))
        window.align_res = fixed_alignment(window.dataset)
        estimate = DerotationEstimate(0.75, 0.75, 60.0, 1.0, "fixture")
        with patch.object(window, "_auto_derot_task", return_value=estimate):
            window.run_auto_derot()
            self.assertTrue(window._active_worker.wait(2000))
            window.cb_derot_mode.setCurrentIndex(window.cb_derot_mode.findData("off"))
            self.finish_workers()
        self.assertEqual(window.sp_derot_rate.value(), 0.0)

    def test_comparison_preview_keeps_fractional_scales(self):
        frame = np.zeros((32, 32), dtype=np.float32)
        frame[11:21, 11:21] = 1
        for scale in (1.5, 2.0, 2.5):
            with self.subTest(scale=scale):
                size = int(frame.shape[0] * scale)
                result = self.window._scale_comparison_frame(frame, scale, (size, size))
                self.assertEqual(int(np.count_nonzero(result[size // 2])), int(10 * scale))
                self.assertEqual(int(np.count_nonzero(result[:, size // 2])), int(10 * scale))
        np.testing.assert_array_equal(self.window._scale_comparison_frame(frame, 2.0, (64, 64)),
                                      frame.repeat(2, axis=0).repeat(2, axis=1))

    def test_focused_controls_ignore_wheel_but_canvas_still_zooms(self):
        window = self.window
        window.cb_crop_size.setCurrentIndex(window.cb_crop_size.findData(-1))
        window.sl_play.setEnabled(True)
        window.sl_play.setRange(0, 9)
        window.show()
        self.app.processEvents()

        def wheel(widget, delta):
            center = widget.rect().center()
            event = QWheelEvent(
                QPointF(center), QPointF(widget.mapToGlobal(center)),
                QPoint(), QPoint(0, delta), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase, False,
            )
            self.app.sendEvent(widget, event)
            return event.isAccepted()

        for widget, read in (
            (window.cb_target_mode, window.cb_target_mode.currentIndex),
            (window.sp_crop_custom, window.sp_crop_custom.value),
            (window.sp_param, window.sp_param.value),
            (window.sl_keep, window.sl_keep.value),
            (window.sl_play, window.sl_play.value),
        ):
            with self.subTest(control=widget):
                widget.setFocus()
                self.assertTrue(widget.hasFocus())
                before = read()
                for delta in (-120, 120):
                    self.assertFalse(wheel(widget, delta))
                    self.assertEqual(read(), before)

        before = window.sl_keep.value()
        QTest.keyClick(window.sl_keep, Qt.Key.Key_Right)
        self.assertEqual(window.sl_keep.value(), before + 1)
        canvas = window.viewer.canvas
        canvas.set_image(np.full((20, 20), 64, dtype=np.uint8), np.zeros((20, 20), dtype=np.float32))
        canvas.set_zoom(1.0)
        wheel(canvas, 120)
        self.assertGreater(canvas._zoom, 1.0)

    def test_horizontal_scrolling_and_outside_pixel_readout(self):
        canvas = self.window.viewer.canvas
        frame = np.full((20, 20), 0.25, dtype=np.float32)
        canvas.resize(100, 100)
        canvas.set_image(np.full((20, 20), 64, dtype=np.uint8), frame)
        canvas.set_zoom(1.0)
        event = SimpleNamespace(angleDelta=lambda: QPoint(120, 0), position=lambda: QPointF(50, 50), ignore=Mock())
        canvas.wheelEvent(event)
        self.assertEqual(canvas._zoom, 1.0)
        event.ignore.assert_called_once()
        canvas.cursor_moved_cb = Mock()
        for x, y in ((39.5, 40.5), (40.5, 39.5)):
            canvas.mouseMoveEvent(SimpleNamespace(position=lambda: QPointF(x, y)))
            canvas.cursor_moved_cb.assert_called_with(-1, -1, "")
        canvas.mouseMoveEvent(SimpleNamespace(position=lambda: QPointF(40.5, 40.5)))
        canvas.cursor_moved_cb.assert_called_with(0, 0, "val=0.2500")

    def test_auto_keep_uses_the_selected_square_kernel_after_alignment(self):
        self.window.cb_target_mode.setCurrentIndex(self.window.cb_target_mode.findData("transit"))
        self.window.cb_cam_mode.setCurrentIndex(self.window.cb_cam_mode.findData(True))
        self.window.cb_kernel.setCurrentIndex(self.window.cb_kernel.findData("square"))
        dataset = make_dataset(np.zeros((29, 64, 64), dtype=np.float32), "transit")
        dataset.is_color = True
        dataset.bg_vals = np.zeros((29, 4))
        alignment = fixed_alignment(dataset)
        rng = np.random.default_rng(0)
        alignment.shifts_xy += rng.uniform(-1, 1, size=(29, 2))
        alignment.quality_score = rng.normal(size=29)
        self.window.dataset = dataset
        self.window._after_align(alignment)
        self.finish_workers()
        self.assertEqual(self.window.cb_kernel.currentData(), "square")
        self.assertEqual(len(self.window._get_selected_indices()), 14)
        self.assertAlmostEqual(self.window.sp_param.value(), 0.80)
        self.window.btn_auto_kernel.click()
        self.assertEqual(self.window.cb_kernel.currentData(), "square")

    def test_lunar_keep_and_kernel_preparation_run_off_the_gui_thread(self):
        self.window.cb_target_mode.setCurrentIndex(self.window.cb_target_mode.findData("lunar"))
        self.window.cb_cam_mode.setCurrentIndex(self.window.cb_cam_mode.findData(True))
        self.window.dataset, self.window.align_res = two_ap_phase_fixture()
        self.window._update_button_states()
        on_gui = []

        def keep(*args, **kwargs):
            on_gui.append(QThread.currentThread() == self.app.thread())
            return recommend_keep_pct(*args, **kwargs)

        def sample(*args, **kwargs):
            on_gui.append(QThread.currentThread() == self.app.thread())
            return build_lunar_sampling_plan(*args, **kwargs)

        with patch("ui.main_window.recommend_keep_pct", side_effect=keep), \
             patch("ui.main_window.build_lunar_sampling_plan", side_effect=sample):
            self.window.btn_auto_keep.click()
            self.finish_workers()
            self.window._lunar_sampling_cache = None
            self.window.btn_drizzle.click()
            self.finish_workers()
        self.assertEqual(on_gui, [False, False, False])
        self.assertIsNotNone(self.window.drizzle_res)
        self.assertAlmostEqual(self.window.sp_param.value(), self.window.drizzle_res.param)

    def test_transit_chroma_smoothing_is_available_as_an_opt_in(self):
        self.window.cb_target_mode.setCurrentIndex(self.window.cb_target_mode.findData("transit"))
        self.window.cb_cam_mode.setCurrentIndex(self.window.cb_cam_mode.findData(True))
        self.window.chk_auto_kernel.setChecked(False)
        self.window.sp_param.setValue(0.60)
        y, x = np.mgrid[:64, :64]
        green = 0.65 * np.exp(-((x - 31) ** 2 + (y - 28) ** 2) / 64)
        color_noise = 0.10 * np.sin(y / 1.5)
        frame = green.astype(np.float32)
        frame[::2, ::2] += (green * color_noise)[::2, ::2]
        frame[1::2, 1::2] += (green * color_noise)[1::2, 1::2]
        dataset = make_dataset(np.repeat(frame[None, ...], 8, axis=0), "transit")
        dataset.is_color = True
        dataset.bg_vals = np.zeros((8, 4))
        self.window.dataset = dataset
        self.window.align_res = fixed_alignment(dataset)
        self.assertFalse(self.window.chk_transit_chroma.isHidden())
        self.assertFalse(self.window.chk_transit_chroma.isChecked())
        self.window.run_drizzle_now()
        self.finish_workers()
        raw = self.window.drizzle_res.image_0to1

        self.window.chk_transit_chroma.setChecked(True)
        self.window.run_drizzle_now()
        self.finish_workers()
        processed = self.window.drizzle_res.image_0to1
        np.testing.assert_array_equal(processed[..., 1], raw[..., 1])
        self.assertGreater(float(np.max(np.abs(processed[..., 0] - raw[..., 0]))), 0.005)
