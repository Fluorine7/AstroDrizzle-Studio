"""AVI decoding that preserves raw sensor planes and already decoded RGB frames."""

from __future__ import annotations

import math
import re
from threading import Lock

import numpy as np


_BAYER_FORMAT = re.compile(r"bayer_(rggb|grbg|gbrg|bggr)(8|16[bl]e)")
_GRAY_FORMAT = re.compile(r"gray(?:8|(?:9|10|12|14|16)[bl]e)?")


class AviReader:
    """Read the first AVI video stream in display order, with a sequential decode cache."""

    def __init__(self, path: str):
        try:
            import av
        except ImportError as exc:
            raise ValueError("读取 AVI 需要 PyAV，请安装 requirements.txt 中的依赖") from exc

        self.path = path
        self._av = av
        self._lock = Lock()
        self._container = None
        self._frames = None
        self._index = -1
        self._last = None
        try:
            stream = self._open_decoder()
            first = next(self._frames, None)
            if first is None:
                raise ValueError("AVI 没有可解码的视频帧")
            self.height, self.width = first.height, first.width
            self._format = first.format.name
            bayer = _BAYER_FORMAT.fullmatch(self._format)
            self.detected_bayer = bayer.group(1).upper() if bayer else None
            self._raw = bayer is not None or _GRAY_FORMAT.fullmatch(self._format) is not None
            self._indexed = self._format == "pal8"
            self.is_rgb = not self._raw and not self._indexed
            if self._indexed:
                indices, palette = first.to_ndarray()
                self.is_rgb = not self._gray_palette(palette)
                pixels = palette[indices, 1:4] if self.is_rgb else indices
                self.pixel_depth = 8
            else:
                bits = (first.format.bits_per_pixel if bayer
                        else max(component.bits for component in first.format.components))
                self.pixel_depth = bits if self._raw else (16 if bits > 8 else 8)
                pixels = self._pixels(first)

            fps = float(stream.average_rate or stream.base_rate or 30)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            self._start_time = first.time or 0.0
            self._last = (pixels, 0.0)
            self._index = 0
            self.frame_count = stream.frames
            if self.frame_count <= 0:
                count = 1 + sum(1 for _ in self._frames)
                self._close_decoder()
                self.frame_count = count
        except BaseException:
            self._close_decoder()
            raise

    def _open_decoder(self):
        self._container = self._av.open(self.path, mode="r")
        if self._container.format.name != "avi" or not self._container.streams.video:
            raise ValueError("文件不是带视频流的 AVI")
        stream = self._container.streams.video[0]
        self._frames = iter(self._container.decode(stream))
        self._index = -1
        return stream

    def _close_decoder(self) -> None:
        self._frames = None
        if self._container is not None:
            self._container.close()
            self._container = None

    @staticmethod
    def _gray_palette(palette: np.ndarray) -> bool:
        return bool(np.all(palette[:, 1:2] == palette[:, 2:4]))

    def _pixels(self, frame) -> np.ndarray:
        if (frame.width, frame.height, frame.format.name) != (self.width, self.height, self._format):
            raise ValueError("AVI 视频途中改变了尺寸或像素格式")
        if self._indexed:
            indices, palette = frame.to_ndarray()
            if self.is_rgb:
                return palette[indices, 1:4]
            if not self._gray_palette(palette):
                raise ValueError("AVI 视频途中从灰度调色板切换成了彩色调色板")
            # Monochrome cameras also put Bayer ADUs in 8-bit palette indices.
            return indices
        if self._raw:
            plane = frame.planes[0]
            dtype = np.uint8 if self.pixel_depth <= 8 else (">u2" if self._format.endswith("be") else "<u2")
            row_bytes = plane.line_size
            offset = (self.height - 1) * -row_bytes if row_bytes < 0 else 0
            pixels = np.ndarray((self.height, self.width), dtype, buffer=plane, offset=offset,
                                strides=(row_bytes, np.dtype(dtype).itemsize))
            return pixels.astype(np.uint8 if self.pixel_depth <= 8 else np.uint16, copy=True)
        return frame.to_ndarray(format="rgb24" if self.pixel_depth == 8 else "rgb48le")

    def read_frame(self, index: int, y_band: tuple[int, int] | None = None) -> tuple[np.ndarray, float]:
        if not 0 <= index < self.frame_count:
            raise IndexError(f"AVI 帧号超出范围: {index}")
        with self._lock:
            if self._last is None or index != self._index:
                try:
                    if self._frames is None or index < self._index:
                        self._close_decoder()
                        self._open_decoder()
                    for position in range(self._index + 1, index + 1):
                        frame = next(self._frames, None)
                        if frame is None:
                            raise ValueError(f"AVI 在第 {position + 1} 帧提前结束")
                    timestamp = frame.time - self._start_time if frame.time is not None else index / self.fps
                    self._last = self._pixels(frame), timestamp
                    self._index = index
                except BaseException:
                    self._close_decoder()
                    self._last = None
                    self._index = -1
                    raise
            pixels, timestamp = self._last
            if y_band is not None:
                pixels = pixels[slice(*y_band)]
            return pixels.copy(), timestamp

    def close(self) -> None:
        with self._lock:
            self._close_decoder()
            self._last = None
            self._index = -1
