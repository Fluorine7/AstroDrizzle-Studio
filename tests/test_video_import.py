import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QStandardPaths
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from core.drizzle import run_drizzle
from core.extractor import extract_sequence
from core.io_formats import FrameSequence, write_fits_float32
from core.registration import align_and_score
from ui.main_window import MainWindow


def write_ser(path, frames, depth, flag, color_id=0, timestamps=None):
    height, width = frames.shape[1:]
    header = bytearray(178)
    header[:14] = b"LUCAM-RECORDER"
    struct.pack_into("<7I", header, 14, 0, color_id, flag, width, height, depth, len(frames))
    # Npoint writes the 0 flag with native little-endian pixel samples.
    dtype = "u1" if depth <= 8 else ("<u2" if flag == 0 else ">u2")
    trailer = b"" if timestamps is None else np.asarray(timestamps, dtype="<i8").tobytes()
    path.write_bytes(header + frames.astype(dtype).tobytes() + trailer)


def write_avi(path, frames, codec, input_format, output_format, tag=None):
    import av

    with av.open(str(path), "w", format="avi") as container:
        stream = container.add_stream(codec, rate=24)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = output_format
        if tag:
            stream.codec_context.codec_tag = tag
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(frame, format=input_format)
            container.mux(stream.encode(video_frame))
        container.mux(stream.encode())


class TestSerImport(unittest.TestCase):
    def test_ser_uses_npoint_pixel_endian_flags_and_little_endian_timestamps(self):
        frames = np.array([[[0x1234, 0xabcd], [0x01fe, 0xf000]],
                           [[0x0067, 0xbe22], [0xdead, 0x00f0]]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as folder:
            for flag in (0, 1):
                with self.subTest(flag=flag):
                    path = Path(folder) / f"camera-{flag}.ser"
                    write_ser(path, frames, 16, flag, color_id=9,
                              timestamps=(639311780966234624, 639311780966324992))
                    sequence = FrameSequence(str(path))
                    self.assertEqual(sequence.detected_bayer, "GRBG")
                    self.assertEqual(sequence.ser_info.little_endian, flag == 0)
                    full, time = sequence.read_frame(0)
                    band, later = sequence.read_frame(1, y_band_td=(1, 2))
                    np.testing.assert_array_equal(full, frames[0])
                    np.testing.assert_array_equal(band, frames[1, 1:])
                    self.assertEqual(band.dtype, np.uint16)
                    self.assertEqual(time, 0.0)
                    self.assertAlmostEqual(later, 0.0090368)

    def test_ser_uses_declared_depth_to_set_range_and_accepts_no_trailer(self):
        frames = np.array([[[17, 4095], [1024, 0]], [[15, 1], [1000, 2]]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mono12.ser"
            write_ser(path, frames, 12, 0)
            sequence = FrameSequence(str(path))
            self.assertEqual(sequence.raw_max, 4095.0)
            np.testing.assert_array_equal(sequence.read_frame(0)[0], frames[0])
            self.assertIsNone(sequence.read_frame(0)[1])
            np.testing.assert_allclose(sequence.get_ser_timestamps(), [0.0, 1 / 30.0])


@unittest.skipUnless(importlib.util.find_spec("av"), "PyAV is required for AVI fixtures")
class TestAviImport(unittest.TestCase):
    def test_avi_reads_gray_samples_in_order_at_both_depths(self):
        pattern = np.arange(48 * 66).reshape(48, 66)
        with tempfile.TemporaryDirectory() as folder:
            for bits, codec, fmt, tag in ((8, "rawvideo", "gray", "Y800"), (16, "ffv1", "gray16le", None)):
                with self.subTest(bits=bits):
                    dtype = np.uint8 if bits == 8 else np.uint16
                    frames = np.array([pattern * 83 + k * 137 for k in range(4)]).astype(dtype)
                    path = Path(folder) / f"mono-{bits}.avi"
                    write_avi(path, frames, codec, fmt, fmt, tag)
                    sequence = FrameSequence(str(path))
                    try:
                        self.assertEqual((len(sequence), sequence.width, sequence.height), (4, 66, 48))
                        self.assertFalse(sequence.is_rgb)
                        self.assertEqual(sequence.raw_max, 2**bits - 1)
                        frame, t = sequence.read_frame(3)
                        np.testing.assert_array_equal(frame, frames[3])
                        self.assertAlmostEqual(t, 3 / 24)
                        band, t = sequence.read_frame(1, y_band_td=(1, 7))
                        np.testing.assert_array_equal(band, frames[1, 1:7])
                        self.assertAlmostEqual(t, 1 / 24)
                        self.assertEqual(frame.dtype, dtype)
                    finally:
                        sequence.close()

    def test_native_bayer_avi_preserves_pixel_depth_and_samples(self):
        import av

        pattern = np.arange(24 * 32).reshape(24, 32) * 83
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bayer.avi"
            path.touch()
            for bits, byte_order in ((8, ""), (16, "le"), (16, "be")):
                with self.subTest(bits=bits, byte_order=byte_order):
                    samples = pattern.astype({"": "u1", "le": "<u2", "be": ">u2"}[byte_order])
                    frame = av.VideoFrame(32, 24, f"bayer_rggb{bits}{byte_order}")
                    plane = frame.planes[0]
                    data = np.zeros((24, plane.line_size), dtype=np.uint8)
                    data[:, :32 * samples.itemsize] = samples.view(np.uint8)
                    plane.update(data.tobytes())
                    stream = SimpleNamespace(average_rate=30, base_rate=30, frames=1)
                    container = SimpleNamespace(
                        format=SimpleNamespace(name="avi"),
                        streams=SimpleNamespace(video=[stream]),
                        decode=lambda _: iter([frame]),
                        close=lambda: None,
                    )
                    with patch.object(av, "open", return_value=container):
                        sequence = FrameSequence(str(path))
                        try:
                            self.assertEqual(sequence.bitpix, bits)
                            self.assertEqual(sequence.raw_max, 2**bits - 1)
                            self.assertEqual(sequence.detected_bayer, "RGGB")
                            np.testing.assert_array_equal(sequence.read_frame(0)[0], samples)
                        finally:
                            sequence.close()

    def test_rgb_avi_reconstruction_preserves_three_distinct_channels(self):
        y, x = np.mgrid[:64, :64] - 32
        texture = np.rint(58 * np.exp(-((x - 2)**2 + (y + 1)**2) / 70) + 10 * np.exp(-((x + 12)**2 + y**2) / 10))
        frame = (texture[..., None] * np.array([1, 2, 3]) + [5, 10, 15]).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "color.avi"
            write_avi(path, np.repeat(frame[None], 5, axis=0), "ffv1", "rgb24", "bgr0")
            for mode in ("planet", "lunar"):
                with self.subTest(mode=mode):
                    sequence = FrameSequence(str(path))
                    self.assertTrue(sequence.is_rgb)
                    try:
                        dataset = extract_sequence(sequence, mode, False, "RGGB")
                        np.testing.assert_array_equal(dataset.rgb_crops[0], np.moveaxis(frame, -1, 0))
                        self.assertTrue(np.shares_memory(dataset.crops, dataset.rgb_crops))
                        np.testing.assert_allclose(dataset.timestamps_sec, np.arange(5) / 24)
                        alignment = align_and_score(dataset, True, "RGGB")
                        result = run_drizzle(dataset, alignment, np.arange(5), False, "RGGB",
                                             scale=1.0, out_size=64, kernel="square", param=1.0,
                                             use_flux_norm=False)
                        self.assertTrue(result.is_color)
                        self.assertEqual(result.image_0to1.shape, (64, 64, 3))
                        self.assertGreater(float(result.image_0to1[..., 0].max()), .18)
                        np.testing.assert_allclose(result.image_0to1[..., 1], 2 * result.image_0to1[..., 0], atol=1e-6)
                        np.testing.assert_allclose(result.image_0to1[..., 2], 3 * result.image_0to1[..., 0], atol=1e-6)
                    finally:
                        sequence.close()


@unittest.skipUnless(importlib.util.find_spec("av"), "PyAV is required for AVI fixtures")
class TestVideoPicker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["astrodrizzle-tests", "-platform", "offscreen"])

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.downloads = root / "Downloads"
        self.downloads.mkdir()
        self.video = self.downloads / "月亮.Avi"
        frames = np.full((2, 24, 32), 100, dtype=np.uint8)
        write_avi(self.video, frames, "rawvideo", "gray", "gray", "Y800")
        with patch.object(QStandardPaths, "writableLocation", return_value=str(self.downloads)):
            self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.error_dialog = self.enterContext(patch.object(QMessageBox, "critical"))

    def test_video_picker_keeps_its_own_start_directory(self):
        fits = self.downloads.parent / "fits"
        fits.mkdir()
        write_fits_float32(str(fits / "frame.fit"), np.full((24, 32), 0.5), False)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(fits)):
            self.window.btn_open_dir.click()
        self.assertEqual(self.window.seq.kind, "fits_dir")

        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(self.video), "")) as picker:
            self.window.btn_open_video.click()
        self.assertEqual(picker.call_args.args[2], str(self.downloads))
        self.assertEqual(self.window.seq.kind, "avi")
        self.assertEqual(len(self.window.seq), 2)
        self.error_dialog.assert_not_called()

    def test_video_only_folder_opens_picker_in_that_folder(self):
        with (
            patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.downloads)),
            patch.object(QFileDialog, "getOpenFileName", return_value=(str(self.video), "")) as picker,
        ):
            self.window.btn_open_dir.click()

        picker.assert_called_once()
        self.assertEqual(picker.call_args.args[2], str(self.downloads))
        self.assertEqual(self.window.seq.kind, "avi")
        self.error_dialog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
