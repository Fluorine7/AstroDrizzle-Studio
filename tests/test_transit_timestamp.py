import unittest

import numpy as np

from core.extractor import extract_sequence


class TransitSequence:
    source_path = "synthetic"
    kind = "fits_dir"
    is_rgb = False
    raw_max = 65535.0

    def __init__(self, frames):
        self.frames = frames
        _, self.height, self.width = frames.shape
        self.frame_names = [str(k) for k in range(len(frames))]

    def __len__(self):
        return len(self.frames)

    def read_frame(self, index, y_band_td=None):
        frame = self.frames[index]
        return (frame if y_band_td is None else frame[slice(*y_band_td)]), index / 25.0


class TestTransitTimestamp(unittest.TestCase):
    def test_planet_stays_selected_when_a_brighter_target_crosses_the_field(self):
        yy, xx = np.mgrid[:416, :832]
        centers = np.column_stack((np.arange(411, 420), [178, 179, 177, 181, 180, 178, 181, 182, 180]))
        passes = np.arange(80, 801, 90)
        frames = []
        for (cx, cy), crossing_x in zip(centers, passes):
            planet = 10200 * np.exp(-((xx - cx) / 12)**2 - ((yy - cy) / 10)**2)
            intruder = 59000 * np.exp(-((xx - crossing_x) / 11)**2 - ((yy - 226) / 7)**2)
            frames.append((1400 + planet + intruder).astype(np.uint16))

        for crop_size in (128, -2):
            with self.subTest(crop_size=crop_size):
                extracted = extract_sequence(TransitSequence(np.asarray(frames)), "planet", True, "RGGB", crop_size)
                try:
                    self.assertTrue(extracted.included.all())
                    np.testing.assert_allclose(extracted.centroids, centers, atol=0.9)
                    x0, y0 = extracted.origins[4]
                    self.assertGreater(extracted.crops[4, 226 - y0, passes[4] - x0], 50000)
                    self.assertFalse(extracted.static_masks[4, 226 - y0, passes[4] - x0])
                    self.assertTrue(extracted.static_masks[4, 180 - y0, centers[4, 0] - x0])
                    self.assertTrue(np.all(extracted.origins % 2 == 0))
                finally:
                    extracted.close()

    def test_planet_can_drift_across_a_wide_sensor(self):
        yy, xx = np.mgrid[:416, :832]
        centers = np.array([[105, 190], [178, 192], [251, 194], [324, 196], [397, 198], [470, 200]])
        frames = np.array([
            1200 + 17000 * np.exp(-((xx - cx)**2 + (yy - cy)**2) / 100)
            for cx, cy in centers
        ], dtype=np.uint16)
        extracted = extract_sequence(TransitSequence(frames), "planet", True, "RGGB", 128)
        try:
            self.assertTrue(extracted.included.all())
            np.testing.assert_allclose(extracted.centroids, centers, atol=0.5)
        finally:
            extracted.close()

    def test_planet_y_band_and_native_extraction_skip_burned_in_timestamp(self):
        yy, xx = np.mgrid[:512, :560]
        centers = np.array([[344, 337], [346, 340], [348, 341], [352, 343]])
        frames = np.array([
            1200 + 17000 * np.exp(-((xx - cx)**2 + (yy - cy)**2) / 100)
            for cx, cy in centers
        ], dtype=np.uint16)
        frames[:, :24, :280] = 0
        for x in range(5, 260, 19):
            frames[:, 6:19, x:x + 7] = 65535
        for crop_size in (128, -2):
            with self.subTest(crop_size=crop_size):
                extracted = extract_sequence(TransitSequence(frames), "planet", True, "GBRG", crop_size)
                try:
                    self.assertTrue(extracted.included.all())
                    np.testing.assert_allclose(extracted.centroids, centers, atol=0.5)
                    if crop_size == -2:
                        self.assertFalse(extracted.static_masks[:, :24, :280].any())
                        self.assertTrue(extracted.static_masks[0, 337, 344])
                finally:
                    extracted.close()

    def test_varying_timestamp_is_excluded_while_tracking_a_real_near_edge_target(self):
        h, w = 192, 576
        yy, xx = np.mgrid[:h, :w]
        planet = 1200 + 18000 * np.exp(-((xx - 266)**2 + (yy - 104)**2) / 66)
        frames = np.repeat(planet[None, ...], 8, axis=0).astype(np.uint16)
        frames[:, 4::18, 4::18] = 9000  # isolated persistent hot pixels across the sensor
        frames[:, :20, :284] = 0
        for x in range(8, 110, 18):
            frames[:, 5:15, x:x + 7] = 65535
        for k in range(len(frames)):
            x = 133 + 17 * k
            frames[k, 5:15, x:x + 7] = 65535

        target_x = np.array([333, 367, 401, 435, 469, 503])
        target_y = 13
        for k, x in enumerate(target_x, start=1):
            target = 32000 * np.exp(-(((xx - x) / 5)**2 + ((yy - target_y) / 3)**2))
            frames[k] += target.astype(np.uint16)

        for bottom, crop_size in ((False, 128), (True, -2)):
            with self.subTest(bottom=bottom, crop_size=crop_size):
                sequence = TransitSequence(frames[:, ::-1, :] if bottom else frames)
                extracted = extract_sequence(sequence, "transit", True, "GBRG", crop_size)
                try:
                    self.assertEqual(np.flatnonzero(extracted.included).tolist(), list(range(1, 7)))
                    y = h - 1 - target_y if bottom else target_y
                    np.testing.assert_allclose(extracted.centroids[1:7, 0], target_x, atol=0.5)
                    np.testing.assert_allclose(extracted.centroids[1:7, 1], y, atol=0.5)
                    np.testing.assert_allclose(extracted.timestamps_sec, np.arange(8) / 25.0)
                    if bottom:
                        self.assertFalse(extracted.static_masks[:, -20:, :284].any())
                        self.assertFalse(extracted.static_masks[1, h - 1 - 4, 310])
                        self.assertTrue(extracted.static_masks[1, y, target_x[0]])
                        self.assertGreater(extracted.static_masks.mean(), 0.9)
                finally:
                    extracted.close()
