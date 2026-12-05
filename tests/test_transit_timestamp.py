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

    def read_frame(self, index):
        return self.frames[index], index / 25.0


class TestTransitTimestamp(unittest.TestCase):
    def test_varying_timestamp_is_excluded_while_tracking_a_real_near_edge_target(self):
        h, w = 192, 576
        yy, xx = np.mgrid[:h, :w]
        planet = 1200 + 18000 * np.exp(-((xx - 266)**2 + (yy - 104)**2) / 66)
        frames = np.repeat(planet[None, ...], 8, axis=0).astype(np.uint16)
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
                        self.assertTrue(extracted.static_masks[1, y, target_x[0]])
                finally:
                    extracted.close()
