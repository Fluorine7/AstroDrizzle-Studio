"""Interactive astronomy image viewer with wheel zoom, pan, pixel readout, and stretch controls."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, QPointF
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget


class _CanvasWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._pixmap: Optional[QPixmap] = None
        self._raw_float: Optional[np.ndarray] = None  # float64 (H, W, 3) or (H, W) for cursor value readout
        self._zoom: float = 2.0
        self._pan: QPointF = QPointF(0.0, 0.0)
        self._dragging: bool = False
        self._last_pos: QPointF = QPointF()
        self._auto_fit_next: bool = True
        self._show_crosshair: bool = False
        self._ap_boxes: Optional[list[Tuple[float, float, float, bool]]] = None
        self.cursor_moved_cb = None
        self.zoom_changed_cb = None

    def set_image(
        self,
        u8_rgb: Optional[np.ndarray],
        raw_float: Optional[np.ndarray] = None,
        reset_view: bool = False,
        show_crosshair: bool = False,
        ap_boxes: Optional[list[Tuple[float, float, float, bool]]] = None,
    ) -> None:
        self._show_crosshair = bool(show_crosshair)
        self._ap_boxes = ap_boxes
        if u8_rgb is None:
            self._pixmap = None
            self._raw_float = None
            self.update()
            return

        if u8_rgb.ndim == 2:
            arr = np.repeat(u8_rgb[:, :, None], 3, axis=2)
        else:
            arr = u8_rgb
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        h, w, _ = arr.shape
        qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._raw_float = raw_float
        if reset_view or self._auto_fit_next:
            self.fit_to_view()
            self._auto_fit_next = False
        else:
            self.update()

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(0.1, min(20.0, float(zoom)))
        if self.zoom_changed_cb:
            self.zoom_changed_cb(self._zoom)
        self.update()

    def fit_to_view(self) -> None:
        if self._pixmap is None:
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        vw, vh = max(1, self.width() - 24), max(1, self.height() - 24)
        z = min(vw / max(pw, 1), vh / max(ph, 1))
        self._zoom = max(0.1, min(8.0, z))
        self._pan = QPointF(0.0, 0.0)
        if self.zoom_changed_cb:
            self.zoom_changed_cb(self._zoom)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0B0D10"))
        if self._pixmap is None:
            painter.setPen(QColor("#6E7687"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "请点击左上角导入 FITS 文件夹或 SER 视频文件")
            return

        pw = self._pixmap.width() * self._zoom
        ph = self._pixmap.height() * self._zoom
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        x0 = cx - pw / 2.0
        y0 = cy - ph / 2.0

        # Use nearest-neighbor pixel look when zoomed >= 1.5x so drizzled pixels stay crisp & inspectable!
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 1.5)
        painter.drawPixmap(int(round(x0)), int(round(y0)), int(round(pw)), int(round(ph)), self._pixmap)

        # Subtle frame outline
        painter.setPen(QPen(QColor("#2A2F3A"), 1))
        painter.drawRect(int(round(x0)), int(round(y0)), int(round(pw)), int(round(ph)))

        # Optional subtle center crosshair (for verifying subpixel alignment centering)
        if self._show_crosshair:
            pen_ch = QPen(QColor(208, 182, 140, 85), 1, Qt.PenStyle.DashLine)
            painter.setPen(pen_ch)
            gap = 14
            icx = int(round(cx))
            icy = int(round(cy))
            ix0, ix1 = int(round(x0)), int(round(x0 + pw))
            iy0, iy1 = int(round(y0)), int(round(y0 + ph))
            if icx - gap > ix0:
                painter.drawLine(ix0, icy, icx - gap, icy)
            if icx + gap < ix1:
                painter.drawLine(icx + gap, icy, ix1, icy)
            if icy - gap > iy0:
                painter.drawLine(icx, iy0, icx, icy - gap)
            if icy + gap < iy1:
                painter.drawLine(icx, icy + gap, icx, iy1)

        # Optional Lunar Multi-AP boxes overlay
        if self._ap_boxes:
            pen_tex = QPen(QColor(80, 210, 235, 130), 1, Qt.PenStyle.SolidLine)
            pen_smooth = QPen(QColor(210, 175, 110, 90), 1, Qt.PenStyle.DotLine)
            for acx, acy, asz, has_tex in self._ap_boxes:
                half = 0.5 * asz * self._zoom
                px = x0 + acx * self._zoom
                py = y0 + acy * self._zoom
                painter.setPen(pen_tex if has_tex else pen_smooth)
                painter.drawRect(int(round(px - half)), int(round(py - half)), int(round(2.0 * half)), int(round(2.0 * half)))

    def wheelEvent(self, event) -> None:
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = 1.18 if delta > 0 else 1.0 / 1.18
        old_z = self._zoom
        new_z = max(0.1, min(20.0, old_z * factor))
        if abs(new_z - old_z) < 1e-4:
            return
        # Zoom around cursor
        pos = event.position()
        center = QPointF(self.width() / 2.0, self.height() / 2.0) + self._pan
        rel = pos - center
        self._pan -= rel * (new_z / old_z - 1.0)
        self._zoom = new_z
        if self.zoom_changed_cb:
            self.zoom_changed_cb(self._zoom)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._dragging:
            self._pan += pos - self._last_pos
            self._last_pos = pos
            self.update()
        if self._pixmap is not None and self.cursor_moved_cb:
            pw = self._pixmap.width() * self._zoom
            ph = self._pixmap.height() * self._zoom
            x0 = self.width() / 2.0 + self._pan.x() - pw / 2.0
            y0 = self.height() / 2.0 + self._pan.y() - ph / 2.0
            ix = math.floor((pos.x() - x0) / self._zoom)
            iy = math.floor((pos.y() - y0) / self._zoom)
            if 0 <= ix < self._pixmap.width() and 0 <= iy < self._pixmap.height():
                val_str = ""
                if self._raw_float is not None and iy < self._raw_float.shape[0] and ix < self._raw_float.shape[1]:
                    v = self._raw_float[iy, ix]
                    if np.ndim(v) == 0:
                        val_str = f"val={float(v):.4f}"
                    else:
                        val_str = f"RGB=({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})"
                self.cursor_moved_cb(ix, iy, val_str)
            else:
                self.cursor_moved_cb(-1, -1, "")

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit_to_view()


class ImageViewerWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.canvas = _CanvasWidget(self)
        self.info_label = QLabel("缩放: 100%  |  滚轮缩放，拖拽平移，双击适应窗口")
        self.info_label.setStyleSheet("background-color: #161920; color: #9CA3B2; padding: 4px 10px; border-top: 1px solid #262B35; font-size: 11px;")

        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.info_label)

        self._last_zoom = 2.0
        self._last_xy = ""
        self.canvas.zoom_changed_cb = self._on_zoom
        self.canvas.cursor_moved_cb = self._on_cursor

    def _on_zoom(self, z: float) -> None:
        self._last_zoom = z
        self._refresh_info()

    def _on_cursor(self, x: int, y: int, val_str: str) -> None:
        if x >= 0:
            self._last_xy = f"({x}, {y})  {val_str}"
        else:
            self._last_xy = ""
        self._refresh_info()

    def _refresh_info(self) -> None:
        base = f"缩放: {self._last_zoom * 100:.0f}%"
        if self._last_xy:
            self.info_label.setText(f"{base}  |  {self._last_xy}")
        else:
            self.info_label.setText(f"{base}  |  滚轮缩放，拖拽平移，双击适应窗口")
