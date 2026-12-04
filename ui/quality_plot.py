"""Pure-QPainter dark quality curve and time-series photometry plot widget."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget


class QualityPlotWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._sorted_q: Optional[np.ndarray] = None
        self._time_q: Optional[np.ndarray] = None
        self._time_flux: Optional[np.ndarray] = None
        self._keep_pct: float = 50.0
        self._title_left: str = "质量排序曲线 (由高到低)"
        self._title_right: str = "时间轴锐度 & 光度 (蓝=光度 / 金=锐度)"

    def set_data(
        self,
        quality_values: Optional[np.ndarray],
        fluxes: Optional[np.ndarray],
        included: Optional[np.ndarray],
        keep_pct: float,
    ) -> None:
        self._keep_pct = float(keep_pct)
        if quality_values is None or included is None or not np.any(included):
            self._sorted_q = None
            self._time_q = None
            self._time_flux = None
            self.update()
            return

        inc_q = quality_values[included].astype(np.float64)
        self._sorted_q = np.sort(inc_q)[::-1]
        self._time_q = quality_values[included].astype(np.float64)
        if fluxes is not None:
            inc_f = fluxes[included].astype(np.float64)
            med_f = max(float(np.median(inc_f)), 1e-6)
            self._time_flux = inc_f / med_f
        else:
            self._time_flux = None
        self.update()

    def set_keep_pct(self, keep_pct: float) -> None:
        self._keep_pct = float(keep_pct)
        self.update()

    def _downsample(self, arr: np.ndarray, max_pts: int = 360) -> np.ndarray:
        if len(arr) <= max_pts:
            return arr
        idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
        return arr[idx]

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#12151B"))

        if self._sorted_q is None:
            p.setPen(QColor("#6E7687"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "完成“1. 扫描并提取帧”或“2. 亚像素配准”后将在此显示质量分布与时间轴曲线")
            return

        w = self.width()
        h = self.height()
        gap = 16
        pw = (w - 3 * gap) / 2.0
        ph = h - 24
        r_left = QRectF(gap, 12, pw, ph)
        r_right = QRectF(2 * gap + pw, 12, pw, ph)

        self._draw_sorted_panel(p, r_left)
        self._draw_time_panel(p, r_right)

    def _draw_panel_bg(self, p: QPainter, rect: QRectF, title: str) -> QRectF:
        p.setPen(QPen(QColor("#262B35"), 1))
        p.setBrush(QColor("#161920"))
        p.drawRoundedRect(rect, 5, 5)
        p.setPen(QColor("#A8B0C0"))
        f = QFont(self.font())
        f.setPointSize(11)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(rect.x() + 10, rect.y() + 4, rect.width() - 20, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        inner = QRectF(rect.x() + 10, rect.y() + 26, rect.width() - 20, rect.height() - 36)
        # subtle horizontal gridlines
        p.setPen(QPen(QColor("#212630"), 1, Qt.PenStyle.DashLine))
        for frac in (0.25, 0.5, 0.75):
            yy = inner.y() + inner.height() * frac
            p.drawLine(int(inner.x()), int(yy), int(inner.right()), int(yy))
        return inner

    def _draw_sorted_panel(self, p: QPainter, rect: QRectF) -> None:
        inner = self._draw_panel_bg(p, rect, self._title_left)
        arr = self._downsample(self._sorted_q)
        ymin, ymax = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
        if ymax - ymin < 1e-6:
            ymax = ymin + 1.0

        # Draw keep cutoff shaded region
        cut_frac = max(0.0, min(1.0, self._keep_pct / 100.0))
        cut_x = inner.x() + inner.width() * cut_frac
        p.fillRect(QRectF(inner.x(), inner.y(), cut_x - inner.x(), inner.height()), QColor(65, 165, 115, 34))

        path = QPainterPath()
        n = len(arr)
        for i, val in enumerate(arr):
            x = inner.x() + (i / max(n - 1, 1)) * inner.width()
            norm = max(0.0, min(1.0, (float(val) - ymin) / (ymax - ymin)))
            y = inner.bottom() - norm * inner.height()
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        p.setPen(QPen(QColor("#D0B68C"), 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        # Cutoff vertical line
        p.setPen(QPen(QColor("#4EC98B"), 1.5, Qt.PenStyle.DashLine))
        p.drawLine(int(cut_x), int(inner.y()), int(cut_x), int(inner.bottom()))
        p.setPen(QColor("#4EC98B"))
        lbl = f"保留 {self._keep_pct:.0f}%"
        lx = min(cut_x + 4, inner.right() - 78)
        p.drawText(QRectF(lx, inner.y() + 2, 76, 16), Qt.AlignmentFlag.AlignLeft, lbl)

    def _draw_time_panel(self, p: QPainter, rect: QRectF) -> None:
        inner = self._draw_panel_bg(p, rect, self._title_right)
        if self._time_q is None:
            return
        q_arr = self._downsample(self._time_q)
        qmin, qmax = float(np.percentile(q_arr, 2)), float(np.percentile(q_arr, 98))
        if qmax - qmin < 1e-6:
            qmax = qmin + 1.0

        # Plot flux first (blue)
        if self._time_flux is not None:
            f_arr = self._downsample(self._time_flux)
            fmin, fmax = max(0.0, float(np.min(f_arr)) * 0.9), max(1.2, float(np.max(f_arr)) * 1.05)
            path_f = QPainterPath()
            for i, val in enumerate(f_arr):
                x = inner.x() + (i / max(len(f_arr) - 1, 1)) * inner.width()
                norm = max(0.0, min(1.0, (float(val) - fmin) / max(fmax - fmin, 1e-6)))
                y = inner.bottom() - norm * inner.height()
                if i == 0:
                    path_f.moveTo(x, y)
                else:
                    path_f.lineTo(x, y)
            p.setPen(QPen(QColor(90, 169, 230, 175), 1.3))
            p.drawPath(path_f)

        # Plot quality (gold)
        path_q = QPainterPath()
        for i, val in enumerate(q_arr):
            x = inner.x() + (i / max(len(q_arr) - 1, 1)) * inner.width()
            norm = max(0.0, min(1.0, (float(val) - qmin) / (qmax - qmin)))
            y = inner.bottom() - norm * inner.height()
            if i == 0:
                path_q.moveTo(x, y)
            else:
                path_q.lineTo(x, y)
        p.setPen(QPen(QColor("#D0B68C"), 1.5))
        p.drawPath(path_q)
