import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.drizzle import run_drizzle
from core.extractor import extract_sequence
from core.io_formats import FrameSequence, _format_fits_card, apply_display_stretch, write_fits_float32
from core.registration import align_and_score


class TestFitsImport(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write_frame(self, name, frame, *, is_color=False, cards=None):
        path = self.folder / name
        write_fits_float32(str(path), frame, is_color, cards)
        return path

    def test_reads_compatible_frames_from_a_mixed_directory(self):
        frame = np.full((32, 48), 0.25, dtype=np.float32)
        names = []
        for k in range(7):
            cards = [("BAYERPAT", "RGGB", "")] if k >= 5 else None
            names.append(self.write_frame(f"frame-{k}.fit", frame, cards=cards).name)

        (self.folder / "0-bad-header.fit").write_bytes(b"corrupt header")
        short = self.write_frame("0-truncated.fit", frame)
        with short.open("r+b") as stream:
            stream.truncate(2880 + 4)
        self.write_frame("0-other-size.fit", frame[:, :24])
        self.write_frame("0-other-bayer.fit", frame, cards=[("BAYERPAT", "GBRG", "")])
        self.write_frame("0-foreign-rgb.fit", np.repeat(frame[..., None], 3, axis=2), is_color=True)
        sequence = FrameSequence(str(self.folder))
        self.assertEqual(sequence.frame_names, names)
        self.assertEqual(sequence.detected_bayer, "RGGB")
        self.assertEqual({Path(path).name for path, _ in sequence.skipped_fits}, {
            "0-bad-header.fit", "0-truncated.fit", "0-other-size.fit", "0-other-bayer.fit", "0-foreign-rgb.fit",
        })

    def test_normalized_float_targets_survive_detection_and_registration(self):
        y, x = np.mgrid[:112, :224]
        for k in range(7):
            frame = 0.025 + 0.65 * np.exp(-((x - (25 + 27 * k))**2 + (y - 54)**2) / 16)
            self.write_frame(f"frame-{k}.fit", frame)
        sequence = FrameSequence(str(self.folder))
        self.assertEqual(sequence.raw_max, 1.0)
        for mode in ("transit", "planet"):
            with self.subTest(mode=mode):
                dataset = extract_sequence(sequence, mode, False, "RGGB", crop_size=48)
                self.assertTrue(np.all(dataset.included), dataset.exclude_reasons)
                self.assertTrue(np.all(dataset.fluxes > 0))
                alignment = align_and_score(dataset, False, "RGGB")
                self.assertTrue(np.all(np.isfinite(alignment.nrmse)))
                np.testing.assert_allclose(alignment.shifts_xy[:, 0], 25 + 27 * np.arange(7), atol=1.5)

    def test_float_and_signed_integer_normalize_using_declared_datamax(self):
        for bitpix, dtype in ((-32, ">f4"), (32, ">i4")):
            with self.subTest(bitpix=bitpix):
                directory = self.folder / str(bitpix)
                directory.mkdir()
                samples = np.arange(16).reshape(4, 4) * 100
                header = b"".join(_format_fits_card(k, v, c) for k, v, c in (
                    ("SIMPLE", np.bool_(True), ""), ("BITPIX", np.int32(bitpix), ""), ("NAXIS", 2, ""),
                    ("NAXIS1", 4, ""), ("NAXIS2", 4, ""), ("ROWORDER", "TOP-DOWN", ""),
                    ("DATAMAX", np.float32(4095), "像素上限"), ("OBJECT", "月面", ""),
                )) + b"END".ljust(80)
                self.assertIn(rb"\u6708\u9762", header)
                if bitpix == -32:
                    header = header.replace(b"                4095", b"           4.095D+03")
                pixels = samples.astype(dtype).tobytes()
                (directory / "camera.fit").write_bytes(header.ljust(2880) + pixels.ljust(2880, b"\0"))
                sequence = FrameSequence(str(directory))
                self.assertEqual(sequence.raw_max, 4095.0)
                np.testing.assert_array_equal(sequence.read_frame(0)[0], samples)

    def test_partial_timestamps_keep_measured_cadence_across_midnight(self):
        timestamps = [None, "2026-12-05T23:59:58Z", None, "2026-12-06T01:00:02+01:00", "2026-12-06T00:00:04", None]
        frame = np.full((32, 48), 0.25)
        for k, time in enumerate(timestamps):
            self.write_frame(f"frame-{k}.fit", frame, cards=[("DATE-OBS", time, "")] if time else None)
        dataset = extract_sequence(FrameSequence(str(self.folder)), "lunar", False, "RGGB")
        np.testing.assert_array_equal(dataset.timestamps_sec, [0, 2, 4, 6, 8, 10])

    def test_invalid_pixels_do_not_black_out_the_preview(self):
        frame = np.linspace(0.25, 1.0, 100).reshape(10, 10)
        frame[0, :2] = [np.nan, np.inf]
        for mode in ("none", "linear", "gamma", "arcsinh", "extreme"):
            with self.subTest(mode=mode):
                preview = apply_display_stretch(frame, False, stretch_mode=mode)
                np.testing.assert_array_equal(preview[0, :2], [0, 0])
                self.assertGreater(preview[5, 5], 100)
                self.assertEqual(preview[-1, -1], 255)

    def test_small_sources_and_outputs_work_in_compact_and_lunar_modes(self):
        y, x = np.mgrid[:16, :24]
        frame = 0.04 + 0.65 * np.exp(-((x - 12)**2 + (y - 7)**2) / 22)
        for k in range(3):
            self.write_frame(f"frame-{k}.fit", frame)
        sequence = FrameSequence(str(self.folder))
        for mode, size, shape in (("planet", 128, (16, 16)), ("lunar", -2, (16, 24))):
            with self.subTest(mode=mode):
                dataset = extract_sequence(sequence, mode, True, "RGGB", crop_size=size)
                self.assertEqual(dataset.crops.shape[1:], shape)
                alignment = align_and_score(dataset, True, "RGGB")
                result = run_drizzle(dataset, alignment, np.flatnonzero(dataset.included), True, "RGGB",
                                     scale=1.0, out_hw=(5, 8), param=0.6, use_flux_norm=False)
                self.assertEqual(result.image_0to1.shape, (5, 8, 3))
                self.assertGreater(result.weight_stats["G"]["mean"], 0)

    def test_extraction_releases_mapped_storage_after_cancel_or_read_failure(self):
        self.write_frame("frame.fit", np.full((32, 32), 0.25))
        sequence = FrameSequence(str(self.folder))
        make_temp = tempfile.NamedTemporaryFile
        read_frame = sequence.read_frame

        def has_mapping():
            return any(self.folder.glob("*.mmap"))

        def fail_after_allocation(*args, **kwargs):
            if has_mapping():
                raise OSError("read failed after allocating storage")
            return read_frame(*args, **kwargs)

        with (
            patch("core.extractor._CROP_MEMMAP_THRESHOLD", 0),
            patch("core.extractor.tempfile.NamedTemporaryFile",
                  side_effect=lambda **options: make_temp(dir=self.folder, **options)),
        ):
            with self.assertRaises(InterruptedError):
                extract_sequence(sequence, "lunar", False, "RGGB", cancel_flag=has_mapping)
            self.assertFalse(has_mapping())
            with patch.object(sequence, "read_frame", side_effect=fail_after_allocation):
                with self.assertRaisesRegex(OSError, "failed after allocating"):
                    extract_sequence(sequence, "lunar", False, "RGGB")
            self.assertFalse(has_mapping())
