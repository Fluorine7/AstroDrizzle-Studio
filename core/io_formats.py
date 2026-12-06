"""I/O for FITS, SER, AVI, Bayer utilities, and FITS/TIFF/PNG export."""

from __future__ import annotations

import math
import os
import struct
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .avi import AviReader

warnings.filterwarnings("ignore", category=RuntimeWarning)

BAYER_PATTERNS = ("GBRG", "RGGB", "GRBG", "BGGR")
FITS_EXPORT_CREATOR = "AstroDrizzle Studio"
_FITS_DTYPES = {8: np.dtype("u1"), 16: np.dtype(">i2"), 32: np.dtype(">i4"), -32: np.dtype(">f4")}

# Top-left 2x2 mapping in TOP-DOWN image coordinates (y%2, x%2) -> channel index (0=R, 1=G, 2=B)
_BAYER_MAP = {
    "RGGB": ((0, 1), (1, 2)),
    "GRBG": ((1, 0), (2, 1)),
    "GBRG": ((1, 2), (0, 1)),
    "BGGR": ((2, 1), (1, 0)),
}

_SER_COLOR_IDS = {
    0: ("MONO", False, None),
    8: ("RGGB", True, "RGGB"),
    9: ("GRBG", True, "GRBG"),
    10: ("GBRG", True, "GBRG"),
    11: ("BGGR", True, "BGGR"),
    100: ("RGB", True, None),
    101: ("BGR", True, None),
}


def bayer_masks(height: int, width: int, pattern: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean (r_mask, g_mask, b_mask) for a top-down crop starting at even global origin."""
    pat = pattern.upper()
    if pat not in _BAYER_MAP:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    m = _BAYER_MAP[pat]
    yy, xx = np.mgrid[0:height, 0:width]
    gy = yy & 1
    gx = xx & 1
    ch = np.empty((height, width), dtype=np.uint8)
    ch[(gy == 0) & (gx == 0)] = m[0][0]
    ch[(gy == 0) & (gx == 1)] = m[0][1]
    ch[(gy == 1) & (gx == 0)] = m[1][0]
    ch[(gy == 1) & (gx == 1)] = m[1][1]
    return ch == 0, ch == 1, ch == 2


def bayer_channel_slices(pattern: str) -> Dict[str, Tuple[int, int]]:
    """Return {(dy, dx)} slices for R, G1, G2, B in a 2x2 top-down Bayer cell."""
    pat = pattern.upper()
    m = _BAYER_MAP[pat]
    res: Dict[str, Tuple[int, int]] = {}
    g_count = 0
    for dy in (0, 1):
        for dx in (0, 1):
            c = m[dy][dx]
            if c == 0:
                res["R"] = (dy, dx)
            elif c == 2:
                res["B"] = (dy, dx)
            else:
                g_count += 1
                res[f"G{g_count}"] = (dy, dx)
    return res


def _conv2d_3x3(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    p = np.pad(img, 1, mode="edge")
    out = np.zeros_like(img, dtype=np.float64)
    h, w = img.shape
    for dy in range(3):
        for dx in range(3):
            wgt = k[dy, dx]
            if wgt != 0.0:
                out += wgt * p[dy : dy + h, dx : dx + w]
    return out


def quick_debayer(raw: np.ndarray, pattern: str, y0_parity: int = 0, x0_parity: int = 0) -> np.ndarray:
    """Fast pure-NumPy 3x3 bilinear debayer for live preview."""
    raw_f = raw.astype(np.float64)
    h, w = raw_f.shape
    pat = pattern.upper()
    m = _BAYER_MAP[pat]
    yy, xx = np.mgrid[0:h, 0:w]
    gy = (yy + y0_parity) & 1
    gx = (xx + x0_parity) & 1
    ch = np.empty((h, w), dtype=np.uint8)
    ch[(gy == 0) & (gx == 0)] = m[0][0]
    ch[(gy == 0) & (gx == 1)] = m[0][1]
    ch[(gy == 1) & (gx == 0)] = m[1][0]
    ch[(gy == 1) & (gx == 1)] = m[1][1]

    r_mask = (ch == 0).astype(np.float64)
    g_mask = (ch == 1).astype(np.float64)
    b_mask = (ch == 2).astype(np.float64)

    k_rb = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]])
    k_g = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]])
    r = _conv2d_3x3(raw_f * r_mask, k_rb)
    g = _conv2d_3x3(raw_f * g_mask, k_g)
    b = _conv2d_3x3(raw_f * b_mask, k_rb)
    return np.stack([r, g, b], axis=-1)


def parse_fits_header(fp) -> Tuple[Dict[str, str], int]:
    """Parse ASCII FITS header from an open binary file, returning (header_dict, data_offset)."""
    header: Dict[str, str] = {}
    offset = 0
    while True:
        block = fp.read(2880)
        if len(block) < 2880:
            raise ValueError("Unexpected EOF while reading FITS header")
        offset += 2880
        end_found = False
        for i in range(0, 2880, 80):
            card = block[i : i + 80].decode("ascii", errors="replace")
            key = card[:8].strip()
            if key == "END":
                end_found = True
                break
            if "=" in card:
                val_part = card.split("=", 1)[1].split("/", 1)[0].strip()
                header[key] = val_part.strip("' ")
        if end_found:
            break
    return header, offset


def parse_date_obs_seconds(date_str: Optional[str]) -> Optional[float]:
    """Parse a FITS DATE-OBS date and time into UTC seconds."""
    if not date_str:
        return None
    date_str = date_str.strip()
    if "T" not in date_str and "t" not in date_str and " " not in date_str:
        return None
    try:
        instant = datetime.fromisoformat(date_str[:-1] + "+00:00" if date_str.endswith(("Z", "z")) else date_str)
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
        return instant.timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _fits_float(value: str) -> float:
    return float(value.upper().replace("D", "E"))


def _fits_layout(header: Dict[str, str]) -> Tuple[int, int, int, float, float]:
    if int(header.get("NAXIS", 2)) != 2:
        raise ValueError("仅支持未 Debayer 的二维原始 FITS 帧 (NAXIS=2)")
    width, height, bitpix = (int(header[key]) for key in ("NAXIS1", "NAXIS2", "BITPIX"))
    if width <= 0 or height <= 0:
        raise ValueError("FITS 像素尺寸必须为正数")
    if bitpix not in _FITS_DTYPES:
        raise ValueError(f"不支持 FITS BITPIX={bitpix}")
    bzero = _fits_float(header.get("BZERO", "0"))
    bscale = _fits_float(header.get("BSCALE", "1"))
    if not math.isfinite(bzero) or not math.isfinite(bscale) or bscale == 0:
        raise ValueError("FITS 像素标度无效")
    return width, height, bitpix, bzero, bscale


def read_fits_frame_topdown(path: str, y_band_td: Optional[Tuple[int, int]] = None) -> Tuple[Dict[str, str], np.ndarray]:
    """
    Read a 2D FITS frame and return (header, array_topdown).
    If y_band_td=(y0_td, y1_td) is given (in top-down coords), only reads those rows from disk!
    """
    with open(path, "rb") as f:
        header, data_offset = parse_fits_header(f)
        w, h, bitpix, bzero, bscale = _fits_layout(header)
        roworder = header.get("ROWORDER", "BOTTOM-UP").upper()
        is_bottom_up = roworder != "TOP-DOWN"
        dt = _FITS_DTYPES[bitpix]
        bpp = dt.itemsize
        if y_band_td is None:
            raw = f.read(w * h * bpp)
            arr = np.frombuffer(raw, dtype=dt).reshape((h, w))
            if is_bottom_up:
                arr = arr[::-1, :]
        else:
            y0_td, y1_td = y_band_td
            bh = y1_td - y0_td
            if is_bottom_up:
                raw_y0 = h - y1_td
                f.seek(data_offset + raw_y0 * w * bpp)
                raw = f.read(w * bh * bpp)
                arr = np.frombuffer(raw, dtype=dt).reshape((bh, w))[::-1, :]
            else:
                f.seek(data_offset + y0_td * w * bpp)
                raw = f.read(w * bh * bpp)
                arr = np.frombuffer(raw, dtype=dt).reshape((bh, w))

        if bscale != 1.0 or bzero != 0.0:
            arr = arr.astype(np.float64) * bscale + bzero
            # Convert unsigned 16-bit (BITPIX=16, BZERO=32768) cleanly to uint16
            if bitpix == 16 and abs(bzero - 32768.0) < 1e-3 and abs(bscale - 1.0) < 1e-6:
                arr = np.clip(np.round(arr), 0, 65535).astype(np.uint16)
        else:
            arr = arr.copy()

    return header, arr


@dataclass
class SERInfo:
    path: str
    width: int
    height: int
    pixel_depth: int
    color_id: int
    little_endian: bool
    frame_count: int
    has_timestamps: bool
    detected_bayer: Optional[str]


def parse_ser_header(path: str) -> SERInfo:
    with open(path, "rb") as f:
        hdr = f.read(178)
    if len(hdr) != 178 or hdr[:14] != b"LUCAM-RECORDER":
        raise ValueError("SER 文件头无效或已截断")
    color_id, endian_flag, width, height, pixel_depth, frame_count = struct.unpack_from("<6I", hdr, 18)
    if endian_flag not in (0, 1) or not width or not height or not frame_count or not 1 <= pixel_depth <= 16:
        raise ValueError("SER 文件头的字节序、尺寸、位深或帧数无效")
    if color_id not in _SER_COLOR_IDS:
        raise ValueError(f"不支持 SER ColorID {color_id}")

    # Npoint, BJPTrack and other readers use the wire convention: 0 little, 1 big.
    # The flag applies to pixel samples. Header fields and trailer ticks are always little-endian.
    little_endian = endian_flag == 0

    file_size = os.path.getsize(path)
    planes = 3 if color_id in (100, 101) else 1
    bps = 1 if pixel_depth <= 8 else 2
    expected_data = 178 + frame_count * width * height * planes * bps
    if file_size < expected_data:
        raise ValueError("SER 像元数据已截断")
    has_ts = file_size >= expected_data + frame_count * 8
    det_bayer = _SER_COLOR_IDS[color_id][2]
    return SERInfo(
        path=path,
        width=width,
        height=height,
        pixel_depth=pixel_depth,
        color_id=color_id,
        little_endian=little_endian,
        frame_count=frame_count,
        has_timestamps=has_ts,
        detected_bayer=det_bayer,
    )


class NoFitsFramesError(ValueError):
    """The selected directory contains no FITS sequence."""


class FrameSequence:
    """Unified sequence reader for FITS folders and SER/AVI videos, always top-down."""

    def __init__(self, source_path: str):
        self.source_path = source_path
        self.kind: str = ""
        self.files: List[str] = []
        self.ser_info: Optional[SERInfo] = None
        self.avi_reader: Optional[AviReader] = None
        self.is_rgb: bool = False
        self.width: int = 0
        self.height: int = 0
        self.raw_max: float = 255.0
        self.bitpix: int = 8
        self.is_bottom_up_fits: bool = False
        self.detected_bayer: Optional[str] = None
        self.frame_names: List[str] = []
        self.skipped_fits: List[Tuple[str, str]] = []
        self._timestamps_cache: Optional[np.ndarray] = None

        if os.path.isdir(source_path):
            self.kind = "fits_dir"
            self._load_fits_directory()

        elif os.path.isfile(source_path) and source_path.lower().endswith(".ser"):
            self.kind = "ser"
            self.ser_info = parse_ser_header(source_path)
            if self.ser_info.color_id in (100, 101):
                raise ValueError("当前 SER 已是 RGB 彩色格式，请选择未 Debayer 的原始 Bayer/Mono SER")
            self.width = self.ser_info.width
            self.height = self.ser_info.height
            self.bitpix = 8 if self.ser_info.pixel_depth <= 8 else 16
            self.raw_max = float((1 << self.ser_info.pixel_depth) - 1)
            self.detected_bayer = self.ser_info.detected_bayer
            self.frame_names = [f"f{i + 1:05d}" for i in range(self.ser_info.frame_count)]
        elif os.path.isfile(source_path) and source_path.lower().endswith(".avi"):
            self.kind = "avi"
            reader = AviReader(source_path)
            self.avi_reader = reader
            self.width, self.height = reader.width, reader.height
            self.bitpix = 8 if reader.pixel_depth <= 8 else 16
            self.raw_max = float((1 << reader.pixel_depth) - 1)
            self.detected_bayer = reader.detected_bayer
            self.is_rgb = reader.is_rgb
            self.frame_names = [f"f{i + 1:05d}" for i in range(reader.frame_count)]
        else:
            raise ValueError(f"不支持的输入源: {source_path}")

    def _load_fits_directory(self) -> None:
        with os.scandir(self.source_path) as entries:
            paths = sorted(e.path for e in entries if e.name.lower().endswith((".fit", ".fits", ".fts")) and e.is_file())
        candidates = []
        for path in paths:
            try:
                with open(path, "rb") as fd:
                    header, offset = parse_fits_header(fd)
                    if header.get("SWCREATE") == FITS_EXPORT_CREATOR:
                        continue
                    layout = _fits_layout(header)
                    width, height, bitpix, _, _ = layout
                    if os.fstat(fd.fileno()).st_size < offset + width * height * _FITS_DTYPES[bitpix].itemsize:
                        raise ValueError("FITS 像素数据不完整")
                sequence_fields = {key: header[key] for key in ("ROWORDER", "BAYERPAT", "DATAMAX") if key in header}
                candidates.append((path, sequence_fields, layout))
            except (OSError, ValueError, KeyError) as exc:
                self.skipped_fits.append((path, str(exc)))
        if not candidates:
            message = f"文件夹中未找到可用的原始 FITS 帧: {self.source_path}"
            if self.skipped_fits:
                path, reason = self.skipped_fits[0]
                message += f"\n{os.path.basename(path)}: {reason}"
            raise NoFitsFramesError(message)

        # Older exports may have only the filename prefix, without SWCREATE.
        raw = [item for item in candidates if not os.path.basename(item[0]).startswith("AstroDrizzle_")]
        candidates = raw or candidates
        layout = Counter(item[2] for item in candidates).most_common(1)[0][0]
        self.width, self.height, self.bitpix, _, _ = layout
        matching = [(p, h) for p, h, key in candidates if key == layout]
        self.skipped_fits.extend((p, "尺寸、位深或像素标度与主要序列不同") for p, _, key in candidates if key != layout)

        bayers = [header.get("BAYERPAT", "").upper() for _, header in matching]
        bayer_counts = Counter(pattern for pattern in bayers if pattern in BAYER_PATTERNS)
        if bayer_counts:
            self.detected_bayer = bayer_counts.most_common(1)[0][0]
        headers = []
        for (path, header), pattern in zip(matching, bayers):
            if pattern in BAYER_PATTERNS and pattern != self.detected_bayer:
                self.skipped_fits.append((path, "拜耳阵型与主要序列不同"))
                continue
            self.files.append(path)
            headers.append(header)
        self.frame_names = [os.path.basename(p) for p in self.files]
        self.is_bottom_up_fits = headers[0].get("ROWORDER", "BOTTOM-UP").upper() != "TOP-DOWN"

        declared_maxima = []
        for header in headers:
            try:
                value = _fits_float(header.get("DATAMAX", "0"))
            except ValueError:
                continue
            if math.isfinite(value) and value > 0:
                declared_maxima.append(value)
        if declared_maxima:
            self.raw_max = max(declared_maxima)
        elif self.bitpix in (8, 16):
            self.raw_max = float((1 << self.bitpix) - 1)
        else:
            _, sample = read_fits_frame_topdown(self.files[0])
            self.raw_max = max(1.0, float(np.max(sample, where=np.isfinite(sample), initial=0)))

    def __len__(self) -> int:
        return len(self.frame_names)

    def close(self) -> None:
        if self.avi_reader is not None:
            self.avi_reader.close()

    def read_frame(self, idx: int, y_band_td: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, Optional[float]]:
        """Read frame `idx` in TOP-DOWN coordinates, returning (array, timestamp_sec_or_None)."""
        if self.kind == "fits_dir":
            path = self.files[idx]
            try:
                hdr, arr = read_fits_frame_topdown(path, y_band_td=y_band_td)
                if (int(hdr["NAXIS1"]), int(hdr["NAXIS2"]), int(hdr["BITPIX"])) != (self.width, self.height, self.bitpix):
                    raise ValueError("帧的尺寸或位深已改变")
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"读取 FITS 帧失败 {os.path.basename(path)}\n{exc}") from exc
            ts = parse_date_obs_seconds(hdr.get("DATE-OBS"))
            return arr, ts
        if self.avi_reader is not None:
            return self.avi_reader.read_frame(idx, y_band_td)

        assert self.ser_info is not None
        info = self.ser_info
        bps = 1 if info.pixel_depth <= 8 else 2
        frame_bytes = info.width * info.height * bps
        dt = np.dtype(np.uint8) if bps == 1 else (np.dtype("<u2") if info.little_endian else np.dtype(">u2"))
        offset = 178 + idx * frame_bytes
        y0, y1 = y_band_td if y_band_td is not None else (0, info.height)
        with open(info.path, "rb") as f:
            f.seek(offset + y0 * info.width * bps)
            raw = f.read((y1 - y0) * info.width * bps)
        arr = np.frombuffer(raw, dtype=dt).reshape((y1 - y0, info.width))
        arr = arr.astype(np.uint8 if bps == 1 else np.uint16, copy=True)
        ts = None
        if info.has_timestamps:
            ts = float(self.get_ser_timestamps()[idx])
        return arr, ts

    def get_ser_timestamps(self) -> np.ndarray:
        if self._timestamps_cache is not None:
            return self._timestamps_cache
        assert self.ser_info is not None
        info = self.ser_info
        n = info.frame_count
        if not info.has_timestamps:
            self._timestamps_cache = np.arange(n, dtype=np.float64) / 30.0
            return self._timestamps_cache
        bps = 1 if info.pixel_depth <= 8 else 2
        ts_offset = 178 + n * info.width * info.height * bps
        with open(info.path, "rb") as f:
            f.seek(ts_offset)
            ticks = np.frombuffer(f.read(n * 8), dtype="<i8")
        # Convert 100ns ticks relative to frame 0 into seconds
        t_sec = (ticks - ticks[0]).astype(np.float64) * 1e-7
        self._timestamps_cache = t_sec
        return self._timestamps_cache


def _fits_header_text(text: str) -> str:
    return "".join(c if " " <= c <= "~" else c.encode("unicode_escape").decode("ascii") for c in text)


def _format_fits_card(key: str, value, comment: str = "") -> bytes:
    if not (1 <= len(key) <= 8 and key.isascii() and key.isprintable()):
        raise ValueError(f"FITS 关键字无效: {key!r}")
    key_str = f"{key:<8s}"
    if isinstance(value, (bool, np.bool_)):
        val_str = f"{'T' if value else 'F':>20s}"
    elif isinstance(value, (int, np.integer)):
        val_str = f"{int(value):>20d}"
    elif isinstance(value, (float, np.floating)):
        val_str = f"{float(value):>20.10G}"
    elif isinstance(value, str):
        escaped = _fits_header_text(value).replace("'", "''")
        if len(escaped) > 68:
            raise ValueError(f"FITS 关键字 {key} 的文本超过单张卡片可用长度")
        s = f"'{escaped}'"
        val_str = f"{s:<20s}"
    else:
        raise TypeError(f"Unsupported FITS value type: {type(value)}")
    card = f"{key_str}= {val_str}"
    if comment:
        card += f" / {_fits_header_text(comment)}"
    return card[:80].ljust(80).encode("ascii")


def write_fits_float32(
    path: str,
    img_topdown_0to1: np.ndarray,
    is_color: bool,
    extra_cards: Optional[List[Tuple[str, object, str]]] = None,
) -> None:
    """
    Write standard 32-bit float FITS in BOTTOM-UP orientation (matching PixInsight/Siril).
    If is_color=True: shape=(H, W, 3) -> written as NAXIS=3, (3, H, W).
    If is_color=False: shape=(H, W) -> written as NAXIS=2, (H, W).
    """
    if is_color:
        if img_topdown_0to1.ndim != 3 or img_topdown_0to1.shape[2] != 3:
            raise ValueError("Color FITS expects (H, W, 3)")
        h, w, _ = img_topdown_0to1.shape
        bu = img_topdown_0to1[::-1, :, :].astype(">f4")
        planes = np.ascontiguousarray(np.transpose(bu, (2, 0, 1)), dtype=">f4")
        cards = [
            _format_fits_card("SIMPLE", True, "Standard FITS format"),
            _format_fits_card("BITPIX", -32, "IEEE 32-bit floating point"),
            _format_fits_card("NAXIS", 3, "3D RGB image cube"),
            _format_fits_card("NAXIS1", w, "Width in pixels"),
            _format_fits_card("NAXIS2", h, "Height in pixels"),
            _format_fits_card("NAXIS3", 3, "RGB planes (R, G, B)"),
            _format_fits_card("EXTEND", True),
            _format_fits_card("ROWORDER", "BOTTOM-UP", "Standard FITS / PixInsight row order"),
            _format_fits_card("CTYPE3", "RGB", "Color planes"),
        ]
    else:
        arr2d = img_topdown_0to1[:, :, 0] if img_topdown_0to1.ndim == 3 else img_topdown_0to1
        h, w = arr2d.shape
        planes = np.ascontiguousarray(arr2d[::-1, :], dtype=">f4")
        cards = [
            _format_fits_card("SIMPLE", True, "Standard FITS format"),
            _format_fits_card("BITPIX", -32, "IEEE 32-bit floating point"),
            _format_fits_card("NAXIS", 2, "2D Monochrome image"),
            _format_fits_card("NAXIS1", w, "Width in pixels"),
            _format_fits_card("NAXIS2", h, "Height in pixels"),
            _format_fits_card("EXTEND", True),
            _format_fits_card("ROWORDER", "BOTTOM-UP", "Standard FITS / PixInsight row order"),
        ]

    cards.extend([
        _format_fits_card("DATAMIN", 0.0, "Normalized linear scale [0, 1]"),
        _format_fits_card("DATAMAX", 1.0, "Normalized linear scale [0, 1]"),
    ])
    if extra_cards:
        for k, v, c in extra_cards:
            cards.append(_format_fits_card(k, v, c))
    cards.append("END".ljust(80).encode("ascii"))

    hdr_bytes = b"".join(cards)
    hdr_bytes += b" " * ((2880 - (len(hdr_bytes) % 2880)) % 2880)
    raw_bytes = planes.tobytes()
    pad_dat = (2880 - (len(raw_bytes) % 2880)) % 2880
    with open(path, "wb") as f:
        f.write(hdr_bytes)
        f.write(raw_bytes)
        f.write(b"\x00" * pad_dat)


def write_tiff_uint16(path: str, img_topdown_0to1: np.ndarray, is_color: bool) -> None:
    """Write standard uncompressed 16-bit little-endian TIFF (RGB or Grayscale) in TOP-DOWN orientation."""
    if is_color:
        if img_topdown_0to1.ndim != 3 or img_topdown_0to1.shape[2] != 3:
            raise ValueError("Color TIFF expects (H, W, 3)")
        h, w, _ = img_topdown_0to1.shape
        samples = 3
        photometric = 2
        arr = np.clip(np.round(img_topdown_0to1 * 65535.0), 0, 65535).astype("<u2")
    else:
        arr2d = img_topdown_0to1[:, :, 0] if img_topdown_0to1.ndim == 3 else img_topdown_0to1
        h, w = arr2d.shape
        samples = 1
        photometric = 1
        arr = np.clip(np.round(arr2d * 65535.0), 0, 65535).astype("<u2")

    pixel_bytes = np.ascontiguousarray(arr).tobytes()
    n_entries = 12
    ifd_offset = 8
    extra_offset = ifd_offset + 2 + n_entries * 12 + 4
    if samples == 3:
        bps_offset = extra_offset
        xres_offset = bps_offset + 6
    else:
        bps_offset = 16
        xres_offset = extra_offset
    yres_offset = xres_offset + 8
    data_offset = yres_offset + 8

    entries = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, samples, bps_offset),
        (259, 3, 1, 1),
        (262, 3, 1, photometric),
        (273, 4, 1, data_offset),
        (277, 3, 1, samples),
        (278, 4, 1, h),
        (279, 4, 1, len(pixel_bytes)),
        (282, 5, 1, xres_offset),
        (283, 5, 1, yres_offset),
        (296, 3, 1, 2),
    ]

    with open(path, "wb") as f:
        f.write(struct.pack("<2sHI", b"II", 42, ifd_offset))
        f.write(struct.pack("<H", n_entries))
        for tag, typ, cnt, val in entries:
            if typ == 3 and cnt == 1:
                f.write(struct.pack("<HHIHH", tag, typ, cnt, val, 0))
            else:
                f.write(struct.pack("<HHII", tag, typ, cnt, val))
        f.write(struct.pack("<I", 0))
        if samples == 3:
            f.write(struct.pack("<HHH", 16, 16, 16))
        f.write(struct.pack("<II", 72, 1))
        f.write(struct.pack("<II", 72, 1))
        f.write(pixel_bytes)


def apply_display_stretch(
    img_topdown_0to1: np.ndarray,
    is_color: bool,
    stretch_mode: str = "gamma",
    gamma: float = 0.55,
    arcsinh_a: float = 12.0,
    wb_rgb: Optional[Tuple[float, float, float]] = None,
) -> np.ndarray:
    """Apply display stretch returning uint8 array (H, W, 3) or (H, W)."""
    x = np.maximum(img_topdown_0to1, 0.0).astype(np.float32)
    if is_color and wb_rgb is not None:
        x *= np.array(wb_rgb, dtype=np.float32)[None, None, :]

    h, w = x.shape[:2]
    if h * w > 1_000_000:
        st = max(1, int(math.sqrt((h * w) / 400_000)))
        x_stat = x[::st, ::st]
    else:
        x_stat = x

    finite_stat = np.isfinite(x_stat)
    if not np.all(finite_stat):
        x_stat = x_stat[finite_stat]
    x[~np.isfinite(x)] = 0.0

    if stretch_mode == "none":
        x = np.clip(x, 0.0, 1.0)
    elif stretch_mode == "extreme":
        # Extreme stretch to inspect faint moons / sky seams
        peak = float(np.percentile(x_stat, 99.98)) if x_stat.size else 0.0
        vmax = max(peak * 0.025, 1e-5)
        x = np.clip(x / np.float32(vmax), 0.0, 1.0)
        x = np.power(x, np.float32(0.65))
    else:
        peak = float(np.percentile(x_stat, 99.99)) if x_stat.size else 0.0
        vmax = max(peak, 1e-6)
        x = np.clip(x / np.float32(vmax), 0.0, 1.0)
        if stretch_mode == "gamma":
            x = np.power(x, np.float32(gamma))
        elif stretch_mode == "arcsinh":
            denom = np.float32(math.asinh(arcsinh_a))
            a32 = np.float32(arcsinh_a)
            if is_color and x.ndim == 3:
                lum = np.float32(0.2126) * x[:, :, 0] + np.float32(0.7152) * x[:, :, 1] + np.float32(0.0722) * x[:, :, 2]
                gain = np.where(lum > 1e-9, np.arcsinh(a32 * lum) / (denom * np.maximum(lum, 1e-9)), a32 / denom)
                x = np.clip(x * gain[:, :, None], 0.0, 1.0)
            else:
                x = np.arcsinh(a32 * x) / denom
            x = np.power(x, np.float32(0.90))
        # "linear": leave normalized linear x as-is

    u8 = np.clip(np.rint(x * np.float32(255.0)), 0, 255).astype(np.uint8)
    return u8


def save_preview_png(
    path: str,
    img_topdown_0to1: np.ndarray,
    is_color: bool,
    stretch_mode: str = "gamma",
    gamma: float = 0.55,
    arcsinh_a: float = 12.0,
    wb_rgb: Optional[Tuple[float, float, float]] = None,
) -> None:
    u8 = apply_display_stretch(img_topdown_0to1, is_color, stretch_mode, gamma, arcsinh_a, wb_rgb)
    if u8.ndim == 3 and u8.shape[2] == 1:
        u8 = u8[:, :, 0]
    Image.fromarray(u8).save(path)


EXPORT_FILTERS = (
    "32-bit 线性 FITS (*.fit *.fits)",
    "16-bit 线性 TIFF (*.tif *.tiff)",
    "8-bit 预览 PNG (*.png)",
)


def export_source_stem(source_path: str) -> str:
    """Derive a clean filename stem from the loaded FITS folder or video file."""
    norm = os.path.normpath((source_path or "").strip())
    if not norm or norm in (".", os.sep):
        return "AstroDrizzle"
    name = os.path.basename(norm)
    ext = os.path.splitext(name)[1].lower()
    if os.path.isfile(norm) or ext in (".avi", ".ser", ".fit", ".fits", ".fts"):
        name = os.path.splitext(name)[0]
    cleaned = name.strip()
    return cleaned or "AstroDrizzle"


def resolve_export_target(path: str, selected_filter: str) -> Tuple[str, str]:
    """Resolve output path and normalized format ('fits', 'tiff', or 'png') from dialog choice."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fit", ".fits", ".fts"):
        return path, "fits"
    if ext in (".tif", ".tiff"):
        return path, "tiff"
    if ext == ".png":
        return path, "png"
    flt = (selected_filter or "").upper()
    if "TIFF" in flt:
        return path + ".tif", "tiff"
    if "PNG" in flt:
        return path + ".png", "png"
    return path + ".fit", "fits"
