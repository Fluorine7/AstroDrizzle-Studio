"""Main window for AstroDrizzle Studio."""

from __future__ import annotations

import os
import tempfile
import warnings
from typing import Optional, Tuple

import numpy as np
from PyQt6.QtCore import QEvent, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core import __version__
from core.derotation import (
    MAX_AUTOMATIC_RATE_DEG_PER_MIN,
    DerotationEstimate,
    calc_altaz_rate_deg_per_min,
    estimate_field_rotation,
)
from core.drizzle import (
    DrizzleResult,
    KeepRecommendation,
    KernelRecommendation,
    recommend_drizzle_params,
    recommend_keep_pct,
    recommend_lunar_drizzle_params,
    run_drizzle,
)
from core.extractor import ExtractedDataset, brightest_binned_pixel, extract_sequence, find_timestamp_regions
from core.io_formats import (
    BAYER_PATTERNS,
    EXPORT_FILTERS,
    FITS_EXPORT_CREATOR,
    FrameSequence,
    NoFitsFramesError,
    apply_display_stretch,
    export_source_stem,
    quick_debayer,
    resolve_export_target,
    save_preview_png,
    write_fits_float32,
    write_tiff_uint16,
)
from core.lunar_sampling import LunarSamplingPlan, build_lunar_sampling_plan, lunar_sampling_key
from core.registration import AlignmentResult, align_and_score
from .image_viewer import ImageViewerWidget
from .quality_plot import QualityPlotWidget
from .worker import PipelineWorker

warnings.filterwarnings("ignore", category=RuntimeWarning)

LunarKernelCache = dict[tuple[str, tuple[int, int]], KernelRecommendation]
_VALUE_CONTROLS = (QAbstractSpinBox, QComboBox, QSlider)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"AstroDrizzle Studio v{__version__} — 行星 / 月面 / 空间站幸运成像 Drizzle 工具")
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() >= 1024 and avail.height() >= 680:
                w = min(1440, max(1240, avail.width() - 32))
                h = min(900, max(680, avail.height() - 32))
                self.resize(w, h)
            else:
                self.resize(1440, 900)
        else:
            self.resize(1440, 900)
        self._last_fits_dir = os.path.expanduser("~")
        self._last_video_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        self._last_export_dir = ""

        self.seq: Optional[FrameSequence] = None
        self.dataset: Optional[ExtractedDataset] = None
        self.align_res: Optional[AlignmentResult] = None
        self.drizzle_res: Optional[DrizzleResult] = None
        self._active_worker: Optional[PipelineWorker] = None
        self._preview_raw_frame: Optional[np.ndarray] = None
        self._auto_wb: Optional[Tuple[float, float, float]] = None
        self._play_indices: list[int] = []
        self._current_frame_idx: int = 0
        self._derot_mode_revision = 0
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._lunar_sampling_cache: Optional[tuple[tuple, LunarSamplingPlan, LunarKernelCache]] = None
        self._lunar_kernel_timer = QTimer(self)
        self._lunar_kernel_timer.setSingleShot(True)
        self._lunar_kernel_timer.setInterval(180)
        self._lunar_kernel_timer.timeout.connect(self._refresh_lunar_kernel)

        self._build_ui()
        for control in self.findChildren(_VALUE_CONTROLS):
            control.installEventFilter(self)
        for signal in (
            self.cb_cam_mode.currentIndexChanged, self.cb_bayer.currentIndexChanged,
            self.cb_derot_mode.currentIndexChanged, self.sp_derot_rate.valueChanged,
            self.sp_epoch_offset.valueChanged, self.chk_rgb_align.toggled,
            self.chk_q_weight.toggled, self.chk_auto_kernel.toggled, self.sp_out_custom.valueChanged,
        ):
            signal.connect(self._schedule_lunar_kernel)
        for signal in (
            self.cb_cam_mode.currentIndexChanged, self.cb_derot_mode.currentIndexChanged,
            self.sp_derot_rate.valueChanged, self.sp_epoch_offset.valueChanged,
            self.chk_q_weight.toggled, self.chk_auto_kernel.toggled,
        ):
            signal.connect(self._refresh_compact_kernel)
        self.chk_rgb_align.toggled.connect(self._update_transit_chroma_control)
        self._log("AstroDrizzle Studio 已就绪。支持 FITS 序列、SER 和 AVI 视频。")

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        main_split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(main_split, stretch=1)

        # ---- Left scrollable control dock ----
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(404)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 2, 8, 6)
        left_layout.setSpacing(6)
        left_scroll.setWidget(left_panel)
        main_split.addWidget(left_scroll)

        # 1. Input & Sensor Extraction Group
        g1 = QGroupBox("1. 数据导入与提取")
        g1_l = QVBoxLayout(g1)
        g1_l.setSpacing(5)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_open_dir = QPushButton("打开 FITS 文件夹")
        self.btn_open_video = QPushButton("打开 AVI / SER 文件")
        self.btn_open_dir.clicked.connect(self._on_open_fits_dir)
        self.btn_open_video.clicked.connect(self._on_open_video)
        btn_row.addWidget(self.btn_open_video)
        btn_row.addWidget(self.btn_open_dir)
        g1_l.addLayout(btn_row)

        self.lbl_source = QLabel("未加载数据")
        self.lbl_source.setWordWrap(True)
        self.lbl_source.setProperty("role", "hint")
        g1_l.addWidget(self.lbl_source)

        form1 = QFormLayout()
        self._style_form(form1)
        self.cb_target_mode = QComboBox()
        self.cb_target_mode.addItem("行星 / 缓慢漂移 (土星/木星/火星)", "planet")
        self.cb_target_mode.addItem("月面 / 太阳表面 (多点地貌对齐 AP)", "lunar")
        self.cb_target_mode.addItem("空间站 / 高速凌过 (自动背景抠除)", "transit")
        self.cb_target_mode.currentIndexChanged.connect(self._on_target_mode_changed)

        self.cb_cam_mode = QComboBox()
        self.cb_cam_mode.addItem("彩色 Bayer (OSC)", True)
        self.cb_cam_mode.addItem("黑白 Mono", False)
        self.cb_cam_mode.currentIndexChanged.connect(self._on_sensor_changed)

        self.cb_bayer = QComboBox()
        for pat in BAYER_PATTERNS:
            self.cb_bayer.addItem(f"{pat} (PixInsight/Siril 显示序)", pat)
        self.cb_bayer.currentIndexChanged.connect(self._on_sensor_changed)

        self.cb_crop_size = QComboBox()
        self.cb_crop_size.addItem("原分辨率 (传感器全画幅)", -2)
        for sz in (128, 192, 256, 384, 512, 768, 1024):
            self.cb_crop_size.addItem(f"{sz} × {sz} px", sz)
        self.cb_crop_size.addItem("最大正方形 (传感器短边)", 0)
        self.cb_crop_size.addItem("自定义像素...", -1)
        self.cb_crop_size.setCurrentIndex(1)  # 128 default for planet/compact preview; native remains index 0 in all modes
        self.cb_crop_size.currentIndexChanged.connect(self._on_crop_size_changed)

        self.sp_crop_custom = QSpinBox()
        self.sp_crop_custom.setRange(64, 4096)
        self.sp_crop_custom.setSingleStep(16)
        self.sp_crop_custom.setValue(320)
        self.sp_crop_custom.setSuffix(" px")
        self.sp_crop_custom.setVisible(False)

        crop_row = QHBoxLayout()
        crop_row.setContentsMargins(0, 0, 0, 0)
        crop_row.setSpacing(6)
        crop_row.addWidget(self.cb_crop_size, stretch=1)
        crop_row.addWidget(self.sp_crop_custom)

        form1.addRow("目标模式:", self.cb_target_mode)
        form1.addRow("相机类型:", self.cb_cam_mode)
        form1.addRow("拜耳阵型:", self.cb_bayer)
        form1.addRow("裁切大小:", crop_row)
        g1_l.addLayout(form1)

        self.btn_extract = QPushButton("1. 扫描并提取帧")
        self.btn_extract.setProperty("accent", "primary")
        self.btn_extract.setEnabled(False)
        self.btn_extract.clicked.connect(self.run_extract)
        g1_l.addWidget(self.btn_extract)
        left_layout.addWidget(g1)

        # 2. Unified Registration, Quality Screening & Alt-Az Derotation Group
        g2 = QGroupBox("2. 配准、筛片与消场旋")
        g2_l = QVBoxLayout(g2)
        g2_l.setSpacing(5)

        self.btn_align = QPushButton("2. 亚像素配准与质量评分")
        self.btn_align.setProperty("accent", "primary")
        self.btn_align.setEnabled(False)
        self.btn_align.clicked.connect(self.run_align)
        g2_l.addWidget(self.btn_align)

        keep_row = QHBoxLayout()
        keep_row.setSpacing(6)
        keep_row.addWidget(QLabel("保留比例:"))
        self.sl_keep = QSlider(Qt.Orientation.Horizontal)
        self.sl_keep.setRange(5, 100)
        self.sl_keep.setValue(50)
        self.sl_keep.valueChanged.connect(self._on_keep_changed)
        self.lbl_keep = QLabel("50% (0 帧)")
        self.lbl_keep.setMinimumWidth(78)
        self.lbl_keep.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.btn_restore_all = QPushButton("恢复全部")
        self.btn_restore_all.setToolTip("恢复全部已剔除帧")
        self.btn_restore_all.setFixedWidth(72)
        self.btn_restore_all.setEnabled(False)
        self.btn_restore_all.clicked.connect(self._on_restore_all_frames)
        keep_row.addWidget(self.sl_keep, stretch=1)
        keep_row.addWidget(self.lbl_keep)
        keep_row.addWidget(self.btn_restore_all)
        g2_l.addLayout(keep_row)

        keep_auto_row = QHBoxLayout()
        keep_auto_row.setContentsMargins(0, 0, 0, 0)
        keep_auto_row.setSpacing(6)
        self.chk_auto_keep = QCheckBox("配准后自动推荐保留比例")
        self.chk_auto_keep.setChecked(True)
        self.btn_auto_keep = QPushButton("推荐比例")
        self.btn_auto_keep.setToolTip("根据质量分布曲线与预期 Drizzle 核宽度自动推荐最佳保留比例")
        self.btn_auto_keep.setFixedWidth(72)
        self.btn_auto_keep.setEnabled(False)
        self.btn_auto_keep.clicked.connect(lambda: self._apply_auto_keep_recommendation())
        keep_auto_row.addWidget(self.chk_auto_keep, stretch=1)
        keep_auto_row.addWidget(self.btn_auto_keep)
        g2_l.addLayout(keep_auto_row)

        self.lbl_keep_hint = QLabel("提示：完成配准后将综合质量曲线与核大小推荐保留比例。")
        self.lbl_keep_hint.setWordWrap(True)
        self.lbl_keep_hint.setProperty("role", "hint")
        g2_l.addWidget(self.lbl_keep_hint)

        self.lunar_ap_box = QWidget()
        ap_l = QHBoxLayout(self.lunar_ap_box)
        ap_l.setContentsMargins(0, 2, 0, 0)
        ap_l.setSpacing(6)
        ap_l.addWidget(QLabel("AP 区块:"))
        self.cb_ap_size = QComboBox()
        self.cb_ap_size.addItem("自动 (推荐)", 0)
        for ap_s in (48, 64, 96, 128, 192, 256):
            self.cb_ap_size.addItem(f"{ap_s} × {ap_s} px", ap_s)
        self.chk_show_aps = QCheckBox("显示 AP 网格")
        self.chk_show_aps.setChecked(True)
        self.chk_show_aps.stateChanged.connect(self._refresh_viewer)
        ap_l.addWidget(self.cb_ap_size, stretch=1)
        ap_l.addWidget(self.chk_show_aps)
        self.lunar_ap_box.setVisible(False)
        g2_l.addWidget(self.lunar_ap_box)

        div2 = QFrame()
        div2.setProperty("role", "divider")
        g2_l.addWidget(div2)

        lbl_derot_sub = QLabel("经纬仪消场旋 (Alt-Az Derotation)")
        lbl_derot_sub.setProperty("role", "subhead")
        g2_l.addWidget(lbl_derot_sub)

        form_derot_mode = QFormLayout()
        self._style_form(form_derot_mode)
        self.cb_derot_mode = QComboBox()
        self.cb_derot_mode.addItem("关闭 (赤道仪 / 短时凌过)", "off")
        self.cb_derot_mode.addItem("自动图像测算 (推荐)", "auto")
        self.cb_derot_mode.addItem("手动输入速率", "manual")
        self.cb_derot_mode.addItem("经纬仪公式计算 (纬度/高度/方位)", "formula")
        self.cb_derot_mode.currentIndexChanged.connect(self._on_derot_mode_changed)
        form_derot_mode.addRow("消旋模式:", self.cb_derot_mode)
        g2_l.addLayout(form_derot_mode)

        self.derot_detail_box = QWidget()
        dd_l = QVBoxLayout(self.derot_detail_box)
        dd_l.setContentsMargins(0, 2, 0, 0)
        dd_l.setSpacing(5)

        form3 = QFormLayout()
        self._style_form(form3)
        self.sp_derot_rate = QDoubleSpinBox()
        self.sp_derot_rate.setRange(-MAX_AUTOMATIC_RATE_DEG_PER_MIN, MAX_AUTOMATIC_RATE_DEG_PER_MIN)
        self.sp_derot_rate.setDecimals(3)
        self.sp_derot_rate.setSingleStep(0.05)
        self.sp_derot_rate.setSuffix(" °/min")
        self.sp_derot_rate.setToolTip("经纬仪场旋速率 (°/min)")
        self.sp_derot_rate.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.sp_epoch_offset = QDoubleSpinBox()
        self.sp_epoch_offset.setRange(-180.0, 180.0)
        self.sp_epoch_offset.setDecimals(2)
        self.sp_epoch_offset.setSingleStep(0.5)
        self.sp_epoch_offset.setSuffix(" °")
        self.sp_epoch_offset.setToolTip("目标历元旋转角偏移 (°)")
        self.sp_epoch_offset.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        derot_val_row = QHBoxLayout()
        derot_val_row.setContentsMargins(0, 0, 0, 0)
        derot_val_row.setSpacing(6)
        derot_val_row.addWidget(self.sp_derot_rate, stretch=1)
        derot_val_row.addWidget(self.sp_epoch_offset, stretch=1)

        form3.addRow("速率 / 偏移:", derot_val_row)
        dd_l.addLayout(form3)

        self.formula_box = QWidget()
        f_form = QFormLayout(self.formula_box)
        self._style_form(f_form)
        f_form.setContentsMargins(0, 2, 0, 0)
        f_form.setVerticalSpacing(4)
        self.sp_lat = QDoubleSpinBox()
        self.sp_lat.setRange(-90.0, 90.0)
        self.sp_lat.setValue(22.54)
        self.sp_lat.setSuffix(" °")
        self.sp_alt = QDoubleSpinBox()
        self.sp_alt.setRange(0.0, 89.5)
        self.sp_alt.setValue(45.0)
        self.sp_alt.setSuffix(" °")
        self.sp_az = QDoubleSpinBox()
        self.sp_az.setRange(0.0, 360.0)
        self.sp_az.setValue(180.0)
        self.sp_az.setSuffix(" °")
        for sp in (self.sp_lat, self.sp_alt, self.sp_az):
            sp.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_calc_formula = QPushButton("按天体位置计算速率")
        self.btn_calc_formula.clicked.connect(self._on_calc_formula)
        f_form.addRow("观测纬度:", self.sp_lat)
        f_form.addRow("目标高度角:", self.sp_alt)
        f_form.addRow("目标方位角:", self.sp_az)
        f_form.addRow(self.btn_calc_formula)
        self.formula_box.setVisible(False)
        dd_l.addWidget(self.formula_box)

        self.btn_auto_derot = QPushButton("自动测算场旋")
        self.btn_auto_derot.setEnabled(False)
        self.btn_auto_derot.clicked.connect(lambda: self.run_auto_derot())
        dd_l.addWidget(self.btn_auto_derot)

        g2_l.addWidget(self.derot_detail_box)
        left_layout.addWidget(g2)

        # 3. Drizzle Reconstruction & Export Group
        g4 = QGroupBox("3. Drizzle 重建与导出")
        g4_l = QVBoxLayout(g4)
        g4_l.setSpacing(5)

        form4 = QFormLayout()
        self._style_form(form4)
        self.cb_scale = QComboBox()
        for sc in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            self.cb_scale.addItem(f"{sc:.1f} ×", sc)
        self.cb_scale.setCurrentIndex(2)  # 2.0x default
        self.cb_scale.currentIndexChanged.connect(self._on_scale_changed)

        self.cb_out_size = QComboBox()
        self.cb_out_size.addItem("自动匹配 (裁切×倍率)", 0)
        for osz in (128, 256, 384, 512, 768, 1024, 1536, 2048):
            self.cb_out_size.addItem(f"{osz} × {osz} px", osz)
        self.cb_out_size.addItem("自定义像素...", -1)
        self.cb_out_size.setCurrentIndex(0)  # Auto match default
        self.cb_out_size.currentIndexChanged.connect(self._on_out_size_changed)

        self.sp_out_custom = QSpinBox()
        self.sp_out_custom.setRange(64, 4096)
        self.sp_out_custom.setSingleStep(16)
        self.sp_out_custom.setValue(640)
        self.sp_out_custom.setSuffix(" px")
        self.sp_out_custom.setVisible(False)

        out_row = QHBoxLayout()
        out_row.setContentsMargins(0, 0, 0, 0)
        out_row.setSpacing(6)
        out_row.addWidget(self.cb_out_size, stretch=1)
        out_row.addWidget(self.sp_out_custom)

        self.cb_kernel = QComboBox()
        self.cb_kernel.addItem("Gaussian 高斯核 (平滑)", "gaussian")
        self.cb_kernel.addItem("Square 方形核 (高锐)", "square")
        self.cb_kernel.currentIndexChanged.connect(self._on_kernel_changed)

        self.sp_param = QDoubleSpinBox()
        self.sp_param.setRange(0.15, 1.50)
        self.sp_param.setDecimals(2)
        self.sp_param.setSingleStep(0.05)
        self.sp_param.setValue(0.35)
        self.sp_param.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.btn_auto_kernel = QPushButton("自动推荐")
        self.btn_auto_kernel.setEnabled(False)
        self.btn_auto_kernel.setFixedWidth(74)
        self.btn_auto_kernel.setToolTip("为当前水滴核推荐宽度")
        self.btn_auto_kernel.clicked.connect(lambda: self._apply_auto_kernel_recommendation(log_it=True))

        param_row = QHBoxLayout()
        param_row.setContentsMargins(0, 0, 0, 0)
        param_row.setSpacing(6)
        param_row.addWidget(self.sp_param, stretch=1)
        param_row.addWidget(self.btn_auto_kernel)

        form4.addRow("放大倍率:", self.cb_scale)
        form4.addRow("输出画幅:", out_row)
        form4.addRow("水滴核类型:", self.cb_kernel)
        self.lbl_param_name = QLabel("核半径 σ:")
        form4.addRow(self.lbl_param_name, param_row)
        g4_l.addLayout(form4)

        self.chk_auto_kernel = QCheckBox("配准/调参后自动推荐核参数")
        self.chk_auto_kernel.setChecked(True)
        self.lbl_kernel_hint = QLabel("提示：完成第 2 步亚像素配准后将根据亚像素覆盖密度自动推荐。")
        self.lbl_kernel_hint.setWordWrap(True)
        self.lbl_kernel_hint.setProperty("role", "hint")
        g4_l.addWidget(self.chk_auto_kernel)
        g4_l.addWidget(self.lbl_kernel_hint)

        self.chk_flux_norm = QCheckBox("逐帧光度归一化 (消除薄云闪烁)")
        self.chk_flux_norm.setChecked(True)
        self.chk_q_weight = QCheckBox("质量加权叠加")
        self.chk_q_weight.setChecked(False)
        self.chk_rgb_align = QCheckBox("自动校正 RGB 色差")
        self.chk_rgb_align.setToolTip("以 G 为基准校正 R/B 位移。月面 Bayer 模式也校正可测得的倍率差。")
        self.chk_rgb_align.setChecked(True)
        self.chk_transit_chroma = QCheckBox("抑制凌过色块")
        self.chk_transit_chroma.setToolTip("平滑空间站的局部色度，保留 G 通道的亮度细节。需开启 RGB 色差校正，默认关闭。")
        self._update_transit_chroma_control()
        self.chk_transit_detail = QCheckBox("保留凌过细节")
        self.chk_transit_detail.setToolTip("可选非线性锐化：至少选中 3 帧且视宁度差异很大时，融合少数清晰帧的边缘亮度细节（默认关闭以保持纯线性 Drizzle）。")
        self.chk_transit_detail.setChecked(False)
        self.chk_transit_detail.setVisible(self.cb_target_mode.currentData() == "transit")
        g4_l.addWidget(self.chk_flux_norm)
        g4_l.addWidget(self.chk_q_weight)
        g4_l.addWidget(self.chk_rgb_align)
        g4_l.addWidget(self.chk_transit_chroma)
        g4_l.addWidget(self.chk_transit_detail)

        self.btn_drizzle = QPushButton("3. 执行 Drizzle 重建")
        self.btn_drizzle.setProperty("accent", "gold")
        self.btn_drizzle.setEnabled(False)
        self.btn_drizzle.clicked.connect(self.run_drizzle_now)
        g4_l.addWidget(self.btn_drizzle)

        self.btn_export = QPushButton("导出结果文件...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)
        g4_l.addWidget(self.btn_export)

        left_layout.addWidget(g4)
        left_layout.addStretch(1)

        # ---- Right main workspace ----
        right_split = QSplitter(Qt.Orientation.Vertical)
        main_split.addWidget(right_split)
        main_split.setStretchFactor(1, 1)

        # Top right: viewer + toolbar
        viewer_container = QWidget()
        vc_l = QVBoxLayout(viewer_container)
        vc_l.setContentsMargins(0, 0, 0, 0)
        vc_l.setSpacing(4)

        tb = QHBoxLayout()
        tb.setContentsMargins(6, 4, 6, 2)
        tb.setSpacing(6)
        tb.addWidget(QLabel("视图:"))
        self.cb_view_mode = QComboBox()
        self.cb_view_mode.addItem("Drizzle 结果", "drizzle")
        self.cb_view_mode.addItem("对齐后单帧 (配准居中检查)", "aligned_single")
        self.cb_view_mode.addItem("单帧原始 / 验色", "single")
        self.cb_view_mode.addItem("对齐单帧 vs Drizzle 对比", "compare")
        self.cb_view_mode.addItem("权重覆盖图 (Weight Map)", "weights")
        self.cb_view_mode.currentIndexChanged.connect(self._refresh_viewer)
        tb.addWidget(self.cb_view_mode)

        tb.addWidget(QLabel("拉伸:"))
        self.cb_stretch = QComboBox()
        self.cb_stretch.addItem("Gamma (0.55)", "gamma")
        self.cb_stretch.addItem("Arcsinh 保色", "arcsinh")
        self.cb_stretch.addItem("Linear 线性", "linear")
        self.cb_stretch.addItem("无 (不拉伸)", "none")
        self.cb_stretch.addItem("极暗强拉 (查卫星/接缝)", "extreme")
        self.cb_stretch.currentIndexChanged.connect(self._refresh_viewer)
        tb.addWidget(self.cb_stretch)

        self.chk_wb = QCheckBox("中性白平衡预览")
        self.chk_wb.setChecked(True)
        self.chk_wb.setStyleSheet("padding-right: 6px;")
        self.chk_wb.stateChanged.connect(self._refresh_viewer)
        tb.addWidget(self.chk_wb)

        self.btn_fit = QPushButton("适应")
        self.btn_z1 = QPushButton("1:1")
        self.btn_z4 = QPushButton("4×")
        for b in (self.btn_fit, self.btn_z1, self.btn_z4):
            b.setFixedWidth(48)
        self.btn_fit.clicked.connect(lambda: self.viewer.canvas.fit_to_view())
        self.btn_z1.clicked.connect(lambda: self.viewer.canvas.set_zoom(1.0))
        self.btn_z4.clicked.connect(lambda: self.viewer.canvas.set_zoom(4.0))
        tb.addWidget(self.btn_fit)
        tb.addWidget(self.btn_z1)
        tb.addWidget(self.btn_z4)

        tb.addStretch(1)
        self.lbl_bxt_badge = QLabel("BXT PSF 推荐: -")
        self.lbl_bxt_badge.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        self.lbl_bxt_badge.setStyleSheet("background-color: #202632; color: #D0B68C; border: 1px solid #353D4F; border-radius: 4px; padding: 3px 8px; font-weight: 600;")
        tb.addWidget(self.lbl_bxt_badge)
        vc_l.addLayout(tb)

        self.viewer = ImageViewerWidget()
        vc_l.addWidget(self.viewer, stretch=1)

        # Dedicated Frame Playback & Blink Bar beneath viewer
        self.player_bar = QFrame()
        self.player_bar.setStyleSheet(
            "QFrame { background-color: #131720; border: 1px solid #262E3D; border-radius: 6px; }"
            "QLabel { border: none; background: transparent; }"
        )
        pb_l = QHBoxLayout(self.player_bar)
        pb_l.setContentsMargins(8, 5, 8, 5)
        pb_l.setSpacing(6)

        self.btn_play = QPushButton("▶ 播放")
        self.btn_play.setToolTip("播放 / 暂停闪烁预览 (空格键)")
        self.btn_play.setFixedWidth(74)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._on_play_toggle)
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setToolTip("上一帧 (←)")
        self.btn_prev.setFixedWidth(28)
        self.btn_prev.setEnabled(False)
        self.btn_prev.clicked.connect(lambda: self._on_step_frame(-1))
        self.btn_next = QPushButton("▶")
        self.btn_next.setToolTip("下一帧 (→)")
        self.btn_next.setFixedWidth(28)
        self.btn_next.setEnabled(False)
        self.btn_next.clicked.connect(lambda: self._on_step_frame(1))

        self.cb_play_fps = QComboBox()
        self.cb_play_fps.addItem("5 fps", 200)
        self.cb_play_fps.addItem("10 fps", 100)
        self.cb_play_fps.addItem("15 fps", 67)
        self.cb_play_fps.addItem("25 fps", 40)
        self.cb_play_fps.setCurrentIndex(1)
        self.cb_play_fps.setEnabled(False)
        self.cb_play_fps.currentIndexChanged.connect(self._on_play_fps_changed)

        self.cb_play_filter = QComboBox()
        self.cb_play_filter.addItem("仅有效帧 (跳过剔除)", "included")
        self.cb_play_filter.addItem("仅叠加保留帧 (Top N%)", "top_keep")
        self.cb_play_filter.addItem("全部帧 (含已剔除)", "all")
        self.cb_play_filter.setCurrentIndex(0)
        self.cb_play_filter.setEnabled(False)
        self.cb_play_filter.currentIndexChanged.connect(self._on_play_filter_changed)

        self.sl_play = QSlider(Qt.Orientation.Horizontal)
        self.sl_play.setRange(0, 0)
        self.sl_play.setEnabled(False)
        self.sl_play.valueChanged.connect(self._on_play_scrub)

        self.lbl_play_info = QLabel("未提取帧")
        self.lbl_play_info.setMinimumWidth(145)
        self.lbl_play_info.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_play_info.setStyleSheet("color: #C8D0E0;")

        self.btn_toggle_frame = QPushButton("剔除当前帧")
        self.btn_toggle_frame.setToolTip("剔除或恢复当前预览帧 (X 键)")
        self.btn_toggle_frame.setFixedWidth(96)
        self.btn_toggle_frame.setEnabled(False)
        self.btn_toggle_frame.clicked.connect(self._on_toggle_current_frame)

        pb_l.addWidget(self.btn_play)
        pb_l.addWidget(self.btn_prev)
        pb_l.addWidget(self.btn_next)
        pb_l.addWidget(self.cb_play_fps)
        pb_l.addWidget(self.cb_play_filter)
        pb_l.addWidget(self.sl_play, stretch=1)
        pb_l.addWidget(self.lbl_play_info)
        pb_l.addWidget(self.btn_toggle_frame)
        vc_l.addWidget(self.player_bar)

        right_split.addWidget(viewer_container)

        # Bottom right: tabs (Quality plots, Frame list, Log)
        self.tabs = QTabWidget()
        self.quality_plot = QualityPlotWidget()
        self.tabs.addTab(self.quality_plot, "质量与光度曲线")

        self.table_frames = QTableWidget(0, 5)
        self.table_frames.setHorizontalHeaderLabels(["#", "文件名 / 帧号", "总通量", "锐度评分", "状态"])
        self.table_frames.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_frames.setAlternatingRowColors(True)
        self.table_frames.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table_frames.cellClicked.connect(self._on_table_clicked)
        self._table_toggle_shortcut = QShortcut(QKeySequence("X"), self.table_frames)
        self._table_toggle_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._table_toggle_shortcut.activated.connect(lambda: self._on_table_clicked(self.table_frames.currentRow(), 4))
        self.tabs.addTab(self.table_frames, "帧列表与剔除")

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.tabs.addTab(self.txt_log, "运行日志")

        right_split.addWidget(self.tabs)
        right_split.setSizes([580, 230])

        # ---- Bottom progress bar ----
        status_row = QHBoxLayout()
        status_row.setContentsMargins(4, 0, 4, 0)
        self.lbl_status = QLabel("就绪")
        self.lbl_status.setStyleSheet("color: #A8B0C0;")
        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setFixedWidth(260)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_worker)
        status_row.addWidget(self.lbl_status, stretch=1)
        status_row.addWidget(self.prog_bar)
        status_row.addWidget(self.btn_cancel)
        root.addLayout(status_row)

        # Prevent macOS QComboBox dropdown popups from clipping wider items; expand form combos cleanly
        for cb in (
            self.cb_target_mode,
            self.cb_cam_mode,
            self.cb_bayer,
            self.cb_crop_size,
            self.cb_ap_size,
            self.cb_derot_mode,
            self.cb_scale,
            self.cb_out_size,
            self.cb_kernel,
        ):
            self._configure_combo(cb, expand=True)
        self._configure_combo(self.cb_view_mode, min_popup_w=220, min_chars=8, expand=False)
        self._configure_combo(self.cb_stretch, min_popup_w=190, min_chars=8, expand=False)
        self._configure_combo(self.cb_play_fps, min_popup_w=95, min_chars=5, expand=False)
        self._configure_combo(self.cb_play_filter, min_popup_w=195, min_chars=11, expand=False)
        self._on_derot_mode_changed()

    @staticmethod
    def _style_form(form: QFormLayout) -> None:
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.Wheel and isinstance(obj, _VALUE_CONTROLS):
            # Let Qt propagate scrolling to the enclosing viewport even with keyboard focus.
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        fw = QApplication.focusWidget()
        if isinstance(fw, (QAbstractSpinBox, QLineEdit, QPlainTextEdit)):
            super().keyPressEvent(event)
            return
        if self.dataset is not None:
            k = event.key()
            if k == Qt.Key.Key_Space and self._play_indices:
                self._on_play_toggle()
                event.accept()
                return
            if k == Qt.Key.Key_Left and self._play_indices:
                self._on_step_frame(-1)
                event.accept()
                return
            if k == Qt.Key.Key_Right and self._play_indices:
                self._on_step_frame(1)
                event.accept()
                return
            if k == Qt.Key.Key_X:
                self._on_toggle_current_frame()
                event.accept()
                return
        super().keyPressEvent(event)

    @staticmethod
    def _configure_combo(cb: QComboBox, min_popup_w: int = 240, min_chars: int = 10, expand: bool = False) -> None:
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(min_chars)
        cb.view().setMinimumWidth(min_popup_w)
        if expand:
            cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def closeEvent(self, event) -> None:
        self._stop_playback()
        self._lunar_kernel_timer.stop()
        worker, self._active_worker = self._active_worker, None
        if worker is not None:
            worker.request_cancel()
            worker.wait()
            worker.discard_result()
            worker.deleteLater()
        if self.seq is not None:
            self.seq.close()
        if self.dataset is not None:
            self.dataset.close()
        super().closeEvent(event)

    # ---- Helpers & UI Callbacks ----
    def _log(self, msg: str) -> None:
        self.txt_log.appendPlainText(msg)

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        if busy:
            self._stop_playback()
        for w in (
            self.btn_open_dir, self.btn_open_video, self.btn_extract,
            self.btn_align, self.btn_auto_keep, self.btn_auto_derot,
            self.btn_auto_kernel, self.btn_drizzle, self.btn_export, self.btn_toggle_frame, self.btn_restore_all,
        ):
            w.setEnabled(not busy)
        self.cb_target_mode.setEnabled(not busy)
        self.cb_cam_mode.setEnabled(not busy and not (self.seq is not None and self.seq.is_rgb))
        self.cb_bayer.setEnabled(not busy and self.cb_cam_mode.currentData() is True)
        self.btn_cancel.setEnabled(busy)
        if not busy:
            self._update_button_states()
        if status_text:
            self.lbl_status.setText(status_text)

    def _update_button_states(self) -> None:
        if self.btn_cancel.isEnabled():
            return
        has_seq = self.seq is not None
        has_ds = self.dataset is not None
        has_ar = self.align_res is not None
        has_drz = self.drizzle_res is not None
        has_play = has_ds and len(self._play_indices) > 0
        self.btn_extract.setEnabled(has_seq)
        self.btn_align.setEnabled(has_ds)
        self.btn_auto_keep.setEnabled(has_ar)
        self.btn_auto_derot.setEnabled(has_ar)
        self.btn_auto_kernel.setEnabled(has_ar)
        self.btn_drizzle.setEnabled(has_ar)
        self.btn_export.setEnabled(has_drz)
        self.btn_play.setEnabled(has_play)
        self.btn_prev.setEnabled(has_play)
        self.btn_next.setEnabled(has_play)
        self.sl_play.setEnabled(has_play)
        self.cb_play_fps.setEnabled(has_ds)
        self.cb_play_filter.setEnabled(has_ds)
        self.btn_toggle_frame.setEnabled(has_ds)
        self.btn_restore_all.setEnabled(has_ds)

    def _on_open_fits_dir(self) -> None:
        start_dir = self._last_fits_dir if os.path.isdir(self._last_fits_dir) else os.path.expanduser("~")
        path = QFileDialog.getExistingDirectory(self, "选择包含未 Debayer FITS 帧的文件夹", start_dir)
        if path:
            self._last_fits_dir = path
            self.load_source(path)

    def _on_open_video(self) -> None:
        start_dir = self._last_video_dir if os.path.isdir(self._last_video_dir) else os.path.expanduser("~")
        self._choose_video(start_dir)

    def _choose_video(self, directory: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "打开 AVI 或 SER 视频", directory, "AVI / SER 视频 (*.avi *.AVI *.ser *.SER);;所有文件 (*)",
        )
        if path:
            self._last_video_dir = os.path.dirname(path)
            self.load_source(path)

    def load_source(self, path: str) -> None:
        if self._active_worker is not None:
            return
        seq = None
        try:
            seq = FrameSequence(path)
            arr0, _ = seq.read_frame(0)
        except NoFitsFramesError as exc:
            try:
                with os.scandir(path) as entries:
                    has_video = any(
                        entry.name.lower().endswith((".avi", ".ser")) and entry.is_file()
                        for entry in entries
                    )
            except OSError:
                has_video = False
            if has_video:
                self._choose_video(path)
            else:
                QMessageBox.critical(self, "读取失败", str(exc))
            return
        except Exception as exc:
            if seq is not None:
                seq.close()
            QMessageBox.critical(self, "读取失败", str(exc))
            return

        if self.seq is not None:
            self.seq.close()
        self.seq = seq
        self._preview_raw_frame = arr0
        self._auto_wb = None
        self._clear_extraction()

        idx_native = self.cb_crop_size.findData(-2)
        if idx_native >= 0:
            self.cb_crop_size.setItemText(idx_native, f"原分辨率 ({seq.width}×{seq.height})")

        kind_str = {"fits_dir": "FITS 序列", "ser": "SER 视频", "avi": "AVI 视频"}[seq.kind]
        bayer_hint = f" | 头文件 Bayer: {seq.detected_bayer}" if seq.detected_bayer else ""
        if seq.kind == "avi":
            if seq.is_rgb:
                bayer_hint = " | RGB"
            elif not seq.detected_bayer:
                bayer_hint = " | 单通道；原始 Bayer 视频可手动选择阵列"
        self.lbl_source.setText(f"{os.path.basename(path)} ({kind_str}, {len(seq)} 帧, {seq.width}×{seq.height}, {seq.bitpix}-bit{bayer_hint})")
        self._log(f"已加载 {kind_str}: {path} ({len(seq)} 帧, {seq.width}×{seq.height}, {seq.bitpix}-bit)")
        if seq.skipped_fits:
            self._log(f"已跳过 {len(seq.skipped_fits)} 个不兼容或损坏的 FITS 文件")
            for bad_path, reason in seq.skipped_fits[:12]:
                self._log(f"{os.path.basename(bad_path)} · {reason}")

        rgb_index = self.cb_cam_mode.findData("rgb")
        if seq.is_rgb:
            if rgb_index < 0:
                self.cb_cam_mode.addItem("彩色 RGB（已去马赛克）", "rgb")
                rgb_index = self.cb_cam_mode.findData("rgb")
            self.cb_cam_mode.setCurrentIndex(rgb_index)
        else:
            if rgb_index >= 0:
                self.cb_cam_mode.removeItem(rgb_index)
            mono = (seq.ser_info is not None and seq.ser_info.color_id == 0
                    or seq.kind == "avi" and seq.detected_bayer is None)
            self.cb_cam_mode.setCurrentIndex(self.cb_cam_mode.findData(not mono))
            if seq.detected_bayer in BAYER_PATTERNS:
                idx_b = BAYER_PATTERNS.index(seq.detected_bayer)
                self.cb_bayer.setCurrentIndex(idx_b)
        self.cb_cam_mode.setEnabled(not seq.is_rgb)

        # Heuristic mode hint
        low_p = path.lower()
        if len(seq) < 120 and "iss" in low_p:
            idx_m = self.cb_target_mode.findData("transit")
            if idx_m >= 0:
                self.cb_target_mode.setCurrentIndex(idx_m)
        elif any(tag in low_p for tag in ("moon", "lunar", "sun", "solar", "月", "太阳")):
            idx_m = self.cb_target_mode.findData("lunar")
            if idx_m >= 0:
                self.cb_target_mode.setCurrentIndex(idx_m)
        elif len(seq) >= 300:
            idx_m = self.cb_target_mode.findData("planet")
            if idx_m >= 0:
                self.cb_target_mode.setCurrentIndex(idx_m)

        # Load frame 0 preview for immediate Bayer verification
        idx_single = self.cb_view_mode.findData("single")
        if idx_single >= 0:
            self.cb_view_mode.setCurrentIndex(idx_single)  # single frame preview
        self._refresh_viewer(reset_view=True)
        self._update_button_states()

    def _clear_alignment(self) -> None:
        self.align_res = None
        self.drizzle_res = None
        self._auto_wb = None
        self._lunar_sampling_cache = None
        self._lunar_kernel_timer.stop()
        self._set_psf_badge(None)
        self.lbl_keep_hint.setText("提示：完成配准后将综合质量曲线与核大小推荐保留比例。")
        self.lbl_kernel_hint.setText("提示：完成第 2 步亚像素配准后将根据亚像素覆盖密度自动推荐。")
        if self.cb_derot_mode.currentData() == "auto":
            self.sp_derot_rate.setValue(0.0)

    def _clear_extraction(self) -> None:
        if self.dataset is not None:
            self.dataset.close()
        self.dataset = None
        self._clear_alignment()
        self._rebuild_play_list(keep_current=False)
        self.quality_plot.set_data(None, None, None, self.sl_keep.value())
        self.table_frames.setRowCount(0)
        self._on_keep_changed()

    def _on_target_mode_changed(self) -> None:
        mode = self.cb_target_mode.currentData()
        if self.dataset is not None and self.dataset.mode != mode:
            self._clear_extraction()
            self.cb_view_mode.setCurrentIndex(self.cb_view_mode.findData("single"))
            self.lbl_status.setText("模式已切换，请扫描并提取帧")
        self.lunar_ap_box.setVisible(mode == "lunar")
        self.chk_transit_detail.setVisible(mode == "transit")
        self._update_transit_chroma_control()
        if mode == "transit":
            self.sl_keep.setValue(100)
            self.cb_derot_mode.setCurrentIndex(0)  # off for short transit
            self.sp_param.setValue(0.45 if self.cb_kernel.currentData() == "gaussian" else 0.90)
        elif mode == "lunar":
            self.sl_keep.setValue(40)
            self.cb_derot_mode.setCurrentIndex(0)  # lunar drift typically untracked/short; user can enable alt-az if desired
            self.sp_param.setValue(0.35 if self.cb_kernel.currentData() == "gaussian" else 0.65)
            idx_nat = self.cb_crop_size.findData(-2)
            if idx_nat >= 0:
                self.cb_crop_size.setCurrentIndex(idx_nat)
        else:
            self.sl_keep.setValue(50)
            self.cb_derot_mode.setCurrentIndex(1)  # auto derotation
            self.sp_param.setValue(0.35 if self.cb_kernel.currentData() == "gaussian" else 0.65)
        self._on_keep_changed()
        if self._preview_raw_frame is not None and self.dataset is None:
            self._refresh_viewer(reset_view=True)
        self._update_button_states()

    def _on_sensor_changed(self) -> None:
        if self._active_worker is not None:
            return
        is_color = self.cb_cam_mode.currentData() is True
        self.cb_bayer.setEnabled(is_color)
        self.chk_rgb_align.setEnabled(is_color)
        self._update_transit_chroma_control()
        if self.dataset is not None and (
            self.dataset.is_color != is_color or
            (is_color and self.dataset.bayer_pattern != self.cb_bayer.currentData())
        ):
            self._clear_extraction()
            self.cb_view_mode.setCurrentIndex(self.cb_view_mode.findData("single"))
            self.lbl_status.setText("相机类型或拜耳阵型已切换，请重新提取帧")
            self._update_button_states()
        self._refresh_viewer()

    def _update_transit_chroma_control(self) -> None:
        transit_bayer = self.cb_target_mode.currentData() == "transit" and self.cb_cam_mode.currentData() is True
        self.chk_transit_chroma.setVisible(transit_bayer)
        self.chk_transit_chroma.setEnabled(transit_bayer and self.chk_rgb_align.isChecked())

    def _on_kernel_changed(self) -> None:
        kern = self.cb_kernel.currentData()
        mode = self.cb_target_mode.currentData()
        self.lbl_keep_hint.clear()
        if kern == "gaussian":
            self.lbl_param_name.setText("核半径 σ:")
        else:
            self.lbl_param_name.setText("水滴 pixfrac:")
        if self.align_res is not None and self.chk_auto_kernel.isChecked():
            self._apply_auto_kernel_recommendation()
        else:
            if kern == "gaussian":
                self.sp_param.setValue(0.45 if mode == "transit" else 0.35)
            else:
                self.sp_param.setValue(0.90 if mode == "transit" else 0.65)

    def _on_scale_changed(self) -> None:
        if self.align_res is not None and self.chk_auto_kernel.isChecked():
            if self.align_res.lunar_ap is not None:
                self._schedule_lunar_kernel()
            else:
                self._apply_auto_kernel_recommendation()

    def _schedule_lunar_kernel(self, *_args) -> None:
        worker = self._active_worker
        if (self.align_res is not None and self.align_res.lunar_ap is not None and self.chk_auto_kernel.isChecked()
                and (worker is None or not worker.is_cancelled())):
            self._lunar_kernel_timer.start()

    def _refresh_lunar_kernel(self) -> None:
        if self.align_res is not None and self.align_res.lunar_ap is not None and self.chk_auto_kernel.isChecked():
            self._apply_auto_kernel_recommendation()

    def _refresh_compact_kernel(self, *_args) -> None:
        if self.align_res is not None and self.align_res.lunar_ap is None and self.chk_auto_kernel.isChecked():
            self._apply_auto_kernel_recommendation()

    def _derotation_settings(self) -> tuple[float, float]:
        rate = 0.0 if self.cb_derot_mode.currentData() == "off" else float(self.sp_derot_rate.value())
        return rate, float(self.sp_epoch_offset.value())

    def _lunar_sampling_inputs(self) -> tuple[tuple, dict]:
        assert self.dataset is not None and self.align_res is not None
        rate, epoch = self._derotation_settings()
        return (
            self.dataset, self.align_res, np.flatnonzero(self.dataset.included),
            self.cb_cam_mode.currentData() is True, self.cb_bayer.currentData(),
            float(self.cb_scale.currentData()), self.sl_keep.value() / 100.0,
        ), dict(
            use_quality_weights=self.chk_q_weight.isChecked(), use_rgb_align=self.chk_rgb_align.isChecked(),
            derot_rate_deg_per_min=rate, epoch_offset_deg=epoch,
        )

    def _cached_lunar_sampling(self, key: tuple) -> tuple[Optional[LunarSamplingPlan], LunarKernelCache]:
        cached = self._lunar_sampling_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        return None, {}

    @staticmethod
    def _prepare_lunar_kernel(plan, args, options, kernel, out_hw, progress_cb=None, cancel_flag=None):
        if plan is None:
            if progress_cb is not None:
                progress_cb(0, "正在为月面 AP 选帧…")
            plan = build_lunar_sampling_plan(*args, **options, cancel_flag=cancel_flag)
        if progress_cb is not None:
            progress_cb(0, "正在估算月面 AP 的像素覆盖…")
        rec = recommend_lunar_drizzle_params(plan, kernel, out_hw=out_hw, cancel_flag=cancel_flag)
        return plan, rec

    def _lunar_kernel_is_current(self, plan, out_hw, selected_kernel) -> bool:
        if self.dataset is None or self.align_res is None or self.cb_kernel.currentData() != selected_kernel:
            return False
        args, kwargs = self._lunar_sampling_inputs()
        return plan.key == lunar_sampling_key(*args, **kwargs) and out_hw == self._resolve_out_hw(plan.scale)

    def _apply_auto_kernel_recommendation(self, log_it: bool = False) -> None:
        if self.dataset is None or self.align_res is None:
            return
        self._lunar_kernel_timer.stop()
        is_color = self.cb_cam_mode.currentData() is True
        scale = float(self.cb_scale.currentData())
        kernel = self.cb_kernel.currentData()
        if self.align_res.lunar_ap is not None:
            if self._active_worker is not None:
                self._schedule_lunar_kernel()
                return
            args, options = self._lunar_sampling_inputs()
            plan, recommendations = self._cached_lunar_sampling(lunar_sampling_key(*args, **options))
            out_hw = self._resolve_out_hw(scale)
            request = (kernel, out_hw)
            rec = recommendations.get(request)
            if rec is None:
                def on_ready(output):
                    ready_plan, ready_rec = output
                    if self._lunar_kernel_is_current(ready_plan, out_hw, kernel):
                        recommendations[request] = ready_rec
                        self._lunar_sampling_cache = (ready_plan.key, ready_plan, recommendations)
                        if log_it or self.chk_auto_kernel.isChecked():
                            self._show_kernel_recommendation(ready_rec, log_it)

                self._start_worker(
                    self._prepare_lunar_kernel, on_ready, "正在估算月面 AP 的像素覆盖…",
                    plan, args, options, kernel, out_hw,
                )
                return
        else:
            sel_idx = self._get_selected_indices()
            if sel_idx.size == 0:
                return
            prefer_transit_sharpness = (
                self.dataset.mode == "transit" and not self.chk_q_weight.isChecked()
                and self._derotation_settings() == (0.0, 0.0)
            )
            rec = recommend_drizzle_params(
                self.align_res.shifts_xy, sel_idx, is_color, scale, kernel,
                prefer_transit_sharpness=prefer_transit_sharpness,
                quality_scores=self.align_res.quality_score if self.chk_q_weight.isChecked() else None,
            )
        self._show_kernel_recommendation(rec, log_it)

    def _keep_recommendation_options(self) -> dict:
        scale = float(self.cb_scale.currentData())
        rate, epoch = self._derotation_settings()
        return dict(
            is_color=self.cb_cam_mode.currentData() is True, bayer_pattern=self.cb_bayer.currentData(),
            scale=scale,
            preferred_kernel=self.cb_kernel.currentData(),
            use_quality_weights=self.chk_q_weight.isChecked(),
            use_rgb_align=self.chk_rgb_align.isChecked(),
            derot_rate_deg_per_min=rate,
            epoch_offset_deg=epoch,
            out_hw=self._resolve_out_hw(scale),
        )

    def _apply_auto_keep_recommendation(self, *, automatic: bool = False) -> None:
        dataset, alignment = self.dataset, self.align_res
        if dataset is None or alignment is None or self._active_worker is not None:
            return
        self._lunar_kernel_timer.stop()
        options = self._keep_recommendation_options()
        keep_before = self.sl_keep.value()

        def on_ready(rec: KeepRecommendation) -> None:
            if self.dataset is not dataset or self.align_res is not alignment:
                return
            if (keep_before == self.sl_keep.value() and options == self._keep_recommendation_options()
                    and (not automatic or self.chk_auto_keep.isChecked())):
                self.sl_keep.blockSignals(True)
                self.sl_keep.setValue(rec.keep_pct)
                self.sl_keep.blockSignals(False)
                self._update_keep_labels_and_play()
                self.lbl_keep_hint.setText(rec.reason)
                self._log(rec.reason)
            if self.chk_auto_kernel.isChecked():
                self._apply_auto_kernel_recommendation(log_it=True)

        self._start_worker(recommend_keep_pct, on_ready, "正在推荐保留比例…", dataset, alignment, **options)

    def _show_kernel_recommendation(self, rec: KernelRecommendation, log_it: bool = False) -> None:
        self.cb_kernel.blockSignals(True)
        self.sp_param.blockSignals(True)
        k_idx = self.cb_kernel.findData(rec.kernel)
        if k_idx >= 0 and k_idx != self.cb_kernel.currentIndex():
            self.cb_kernel.setCurrentIndex(k_idx)
            self.lbl_keep_hint.clear()
        self.lbl_param_name.setText("核半径 σ:" if rec.kernel == "gaussian" else "水滴 pixfrac:")
        self.sp_param.setValue(rec.param)
        self.cb_kernel.blockSignals(False)
        self.sp_param.blockSignals(False)
        self.lbl_kernel_hint.setText(rec.reason)
        if log_it:
            self._log(rec.reason)

    def _on_derot_mode_changed(self) -> None:
        self._derot_mode_revision += 1
        dm = self.cb_derot_mode.currentData()
        self.derot_detail_box.setVisible(dm != "off")
        self.formula_box.setVisible(dm == "formula")
        self.sp_derot_rate.setEnabled(dm != "off")
        if dm == "off":
            self.sp_derot_rate.setValue(0.0)

    def _on_calc_formula(self) -> None:
        rate = calc_altaz_rate_deg_per_min(self.sp_lat.value(), self.sp_alt.value(), self.sp_az.value())
        self.sp_derot_rate.setValue(rate)
        self._log(f"按经纬仪公式计算场旋速率: {rate:+.4f} °/min (纬度={self.sp_lat.value()}°, 高度={self.sp_alt.value()}°, 方位={self.sp_az.value()}°)")

    def _start_worker(self, fn, on_done, status_msg: str, *args, discard_result=None, **kwargs) -> None:
        if self._active_worker is not None:
            return
        self._set_busy(True, status_msg)
        self.prog_bar.setValue(0)
        w = PipelineWorker(fn, *args, discard_result=discard_result, **kwargs)
        w.progress.connect(self._on_worker_progress)
        w.succeeded.connect(lambda: self._on_worker_done(w, on_done), Qt.ConnectionType.QueuedConnection)
        w.failed.connect(lambda err: self._on_worker_failed(w, err), Qt.ConnectionType.QueuedConnection)
        self._active_worker = w
        w.start()

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        if self._active_worker is None or self._active_worker.is_cancelled():
            return
        self.prog_bar.setValue(pct)
        self.lbl_status.setText(msg)

    def _on_worker_done(self, worker: PipelineWorker, cb) -> None:
        if self._active_worker is not worker:
            return
        worker.wait()
        if worker.is_cancelled():
            self._on_worker_failed(worker, "操作已取消")
            return
        result = worker.take_result()
        self._active_worker = None
        worker.deleteLater()
        self.prog_bar.setValue(100)
        self._set_busy(False, "完成")
        cb(result)

    def _on_worker_failed(self, worker: PipelineWorker, err: str) -> None:
        if self._active_worker is not worker:
            return
        worker.wait()
        worker.discard_result()
        self._active_worker = None
        worker.deleteLater()
        self._lunar_kernel_timer.stop()
        self._set_busy(False, "已停止 / 出错")
        self._log(f"[错误] {err}")
        if "操作已取消" not in err:
            QMessageBox.warning(self, "处理出错", err.splitlines()[0])

    def _on_cancel_worker(self) -> None:
        if self._active_worker is not None:
            self._lunar_kernel_timer.stop()
            self._active_worker.request_cancel()
            self.lbl_status.setText("正在取消...")

    def _on_crop_size_changed(self) -> None:
        self.sp_crop_custom.setVisible(self.cb_crop_size.currentData() == -1)

    def _on_out_size_changed(self) -> None:
        self.sp_out_custom.setVisible(self.cb_out_size.currentData() == -1)
        self._schedule_lunar_kernel()

    def _resolve_crop_size(self) -> int:
        val = int(self.cb_crop_size.currentData())
        if val == -2:
            return -2
        if val == 0:
            return 0
        if val == -1:
            return (int(self.sp_crop_custom.value()) // 2) * 2
        return val

    def _resolve_out_hw(self, scale: float) -> Tuple[int, int]:
        assert self.dataset is not None
        val = int(self.cb_out_size.currentData())
        if val == 0:
            oh = max(64, (int(round(self.dataset.crop_h * scale)) // 2) * 2)
            ow = max(64, (int(round(self.dataset.crop_w * scale)) // 2) * 2)
            return oh, ow
        if val == -1:
            sz = max(64, (int(self.sp_out_custom.value()) // 2) * 2)
            return sz, sz
        return val, val

    # ---- Step 1: Extract ----
    def run_extract(self) -> None:
        if self.seq is None:
            return
        mode = self.cb_target_mode.currentData()
        is_color = self.cb_cam_mode.currentData() is True
        pat = self.cb_bayer.currentData()
        cs = self._resolve_crop_size()
        self._start_worker(
            extract_sequence,
            self._after_extract,
            "正在扫描并提取目标帧...",
            self.seq,
            mode=mode,
            is_color=is_color,
            bayer_pattern=pat,
            crop_size=cs,
            discard_result=ExtractedDataset.close,
        )

    def _after_extract(self, ds: ExtractedDataset) -> None:
        if self.dataset is not None and self.dataset is not ds:
            self.dataset.close()
        self.dataset = ds
        if self.seq is not None:
            self.seq.close()
        self._clear_alignment()
        n_total = len(ds.crops)
        n_inc = int(ds.included.sum())
        self._log(f"提取完成: 共 {n_total} 帧，自动保留有效帧 {n_inc} 帧 (画幅 {ds.crop_w}×{ds.crop_h})")
        if ds.static_centers:
            self._log(f"检测到静态天体于 ({ds.static_centers[0][0]:.1f}, {ds.static_centers[0][1]:.1f})，已在运动目标裁切框中建立自动掩膜。")

        self._current_frame_idx = 0
        self._rebuild_play_list(keep_current=False)
        self._on_keep_changed()
        self.quality_plot.set_data(ds.lap_norm, ds.fluxes, ds.included, self.sl_keep.value())
        self._populate_frame_table()
        idx_single = self.cb_view_mode.findData("single")
        if idx_single >= 0:
            self.cb_view_mode.setCurrentIndex(idx_single)
        self._refresh_viewer(reset_view=True)
        self._update_button_states()

    # ---- Step 2: Align & Score ----
    def run_align(self) -> None:
        if self.dataset is None:
            return
        is_color = self.cb_cam_mode.currentData() is True
        pat = self.cb_bayer.currentData()
        ap_sz = int(self.cb_ap_size.currentData() or 0)
        self._start_worker(
            align_and_score,
            self._after_align,
            "正在进行亚像素配准与质量分析...",
            self.dataset,
            is_color=is_color,
            bayer_pattern=pat,
            ap_size=ap_sz,
        )

    def _after_align(self, ar: AlignmentResult) -> None:
        self.align_res = ar
        self._lunar_sampling_cache = None
        assert self.dataset is not None
        if ar.lunar_ap is not None:
            n_ap = len(ar.lunar_ap.ap_centers)
            n_tex = int(ar.lunar_ap.has_texture.sum())
            self._log(f"月面多点 AP 配准完成：共 {n_ap} 个 AP 区块 ({ar.lunar_ap.ap_size}×{ar.lunar_ap.ap_size} px)，高纹理 {n_tex} 个。")
        if self.dataset.is_color:
            rx, ry = ar.rgb_offsets_2x[0]
            bx, by = ar.rgb_offsets_2x[2]
            self._log(f"亚像素配准完成。RGB 位移(2× px): R=({rx:+.3f}, {ry:+.3f}), B=({bx:+.3f}, {by:+.3f})")
            if ar.lunar_ap is not None:
                red, _, blue = ar.rgb_scales
                self._log(f"相对 G 的倍率差: R={(red - 1) * 100:+.4f}%, B={(blue - 1) * 100:+.4f}%")
        elif self.dataset.rgb_crops is not None:
            self._log("RGB 视频的 G 通道配准完成，重建将保留三个通道。")
        else:
            self._log("黑白 Mono 亚像素配准完成。")
        self._update_keep_labels_and_play()
        self.quality_plot.set_data(ar.quality_score, self.dataset.fluxes, self.dataset.included, self.sl_keep.value())
        self._populate_frame_table()
        inc_ts = self.dataset.timestamps_sec[self.dataset.included]
        auto_derot = self.cb_derot_mode.currentData() == "auto" and inc_ts.size >= 16 and np.ptp(inc_ts) >= 2.0
        # Rebuild playlist skipping excluded frames, then switch to centered aligned preview
        self._rebuild_play_list(keep_current=True)
        self._update_button_states()
        idx_aligned = self.cb_view_mode.findData("aligned_single")
        if idx_aligned >= 0:
            self.cb_view_mode.setCurrentIndex(idx_aligned)
        self._refresh_viewer(reset_view=True)

        # The recommended frame set and kernel should use the final derotation settings.
        if auto_derot:
            self.run_auto_derot(after_alignment=True)
        else:
            self._recommend_after_alignment()

    def _recommend_after_alignment(self) -> None:
        if self.chk_auto_keep.isChecked():
            self._apply_auto_keep_recommendation(automatic=True)
        elif self.chk_auto_kernel.isChecked():
            self._apply_auto_kernel_recommendation(log_it=True)

    # ---- Step 3: Auto Derot ----
    def run_auto_derot(self, *, after_alignment: bool = False) -> None:
        if self.dataset is None or self.align_res is None:
            return
        revision = self._derot_mode_revision
        current_rate = self.sp_derot_rate.value()
        is_color = self.cb_cam_mode.currentData() is True
        pat = self.cb_bayer.currentData()

        def on_ready(est: DerotationEstimate) -> None:
            if (self._derot_mode_revision == revision and self.sp_derot_rate.value() == current_rate
                    and self.cb_derot_mode.currentData() != "off"):
                self._after_auto_derot(est)
            if after_alignment:
                self._recommend_after_alignment()

        self._start_worker(
            self._auto_derot_task,
            on_ready,
            "正在测算经纬仪场旋速率...",
            self.dataset,
            self.align_res,
            is_color,
            pat,
        )

    @staticmethod
    def _auto_derot_task(ds, ar, is_color, pat, progress_cb=None, cancel_flag=None):
        return estimate_field_rotation(ds, ar, is_color, pat, progress_cb=progress_cb, cancel_flag=cancel_flag)

    def _after_auto_derot(self, est: DerotationEstimate) -> None:
        if not est.usable:
            if self.cb_derot_mode.currentData() == "auto":
                self.sp_derot_rate.setValue(0.0)
            self._log(est.method)
        else:
            self.sp_derot_rate.setValue(est.rate_deg_per_min)
            self._log(f"{est.method}: {est.rate_deg_per_min:+.3f} °/min (总时长 {est.duration_sec:.1f}s, 全程 {est.total_deg:+.3f}°, 相关系数={est.correlation:.4f})")

    # ---- Step 4: Drizzle ----
    def _get_selected_indices(self) -> np.ndarray:
        assert self.dataset is not None
        inc = np.where(self.dataset.included)[0]
        if inc.size == 0:
            return inc
        n_keep = max(1, int(round(len(inc) * self.sl_keep.value() / 100.0)))
        if n_keep >= len(inc):
            return inc
        scores = self.align_res.quality_score[inc] if self.align_res is not None else self.dataset.lap_norm[inc]
        order = np.argsort(scores)
        return inc[order[-n_keep:]]

    def run_drizzle_now(self) -> None:
        if self.dataset is None or self.align_res is None or self._active_worker is not None:
            return
        if self.align_res.lunar_ap is not None:
            sel_idx = np.flatnonzero(self.dataset.included)
        else:
            sel_idx = self._get_selected_indices()
        if sel_idx.size == 0:
            QMessageBox.warning(self, "无法重建", "没有可用帧，请检查保留帧。")
            return

        is_color = self.cb_cam_mode.currentData() is True
        pat = self.cb_bayer.currentData()
        scale = float(self.cb_scale.currentData())
        out_h, out_w = self._resolve_out_hw(scale)
        kernel = self.cb_kernel.currentData()
        rate, epoch_off = self._derotation_settings()
        out_hw = (out_h, out_w)
        args = (self.dataset, self.align_res, sel_idx, is_color, pat)
        options = dict(
            scale=scale,
            out_size=max(out_h, out_w),
            kernel=kernel,
            param=float(self.sp_param.value()),
            use_flux_norm=self.chk_flux_norm.isChecked(),
            use_quality_weights=self.chk_q_weight.isChecked(),
            use_rgb_align=self.chk_rgb_align.isChecked(),
            derot_rate_deg_per_min=rate,
            epoch_offset_deg=epoch_off,
            out_hw=out_hw,
            keep_frac=self.sl_keep.value() / 100.0,
            preserve_transit_detail=self.chk_transit_detail.isChecked(),
            smooth_transit_chroma=self.chk_transit_chroma.isEnabled() and self.chk_transit_chroma.isChecked(),
        )
        if self.align_res.lunar_ap is not None:
            pending = self._lunar_kernel_timer.isActive()
            self._lunar_kernel_timer.stop()
            sampling_args, sampling_options = self._lunar_sampling_inputs()
            plan, recommendations = self._cached_lunar_sampling(lunar_sampling_key(*sampling_args, **sampling_options))
            request = (kernel, out_hw)
            rec = recommendations.get(request)
            options["lunar_plan"] = plan
            if self.chk_auto_kernel.isChecked() and rec is None:
                def prepare_and_project(progress_cb=None, cancel_flag=None):
                    ready_plan, ready_rec = self._prepare_lunar_kernel(
                        plan, sampling_args, sampling_options, kernel, out_hw, progress_cb, cancel_flag,
                    )
                    result = run_drizzle(
                        *args, **(options | {"param": ready_rec.param, "lunar_plan": ready_plan}),
                        progress_cb=progress_cb, cancel_flag=cancel_flag,
                    )
                    return result, ready_plan, ready_rec

                def on_ready(output):
                    result, ready_plan, ready_rec = output
                    if self._lunar_kernel_is_current(ready_plan, out_hw, kernel):
                        recommendations[request] = ready_rec
                        self._lunar_sampling_cache = (ready_plan.key, ready_plan, recommendations)
                        if self.chk_auto_kernel.isChecked():
                            self._show_kernel_recommendation(ready_rec)
                    self._after_drizzle(result)

                self._start_worker(prepare_and_project, on_ready, "正在估算月面 AP 的像素覆盖…")
                return
            if self.chk_auto_kernel.isChecked() and pending:
                options["param"] = rec.param
                self._show_kernel_recommendation(rec)

        self._start_worker(run_drizzle, self._after_drizzle, "正在执行 Drizzle 投影重建...", *args, **options)

    def _after_drizzle(self, res: DrizzleResult) -> None:
        self.drizzle_res = res
        # Estimate neutral white balance from top 1.5% brightest pixels in central region
        if res.is_color:
            im = res.image_0to1
            lum = im.mean(axis=-1)
            thresh = float(np.percentile(lum, 98.8))
            m = lum > max(thresh, 1e-5)
            if np.any(m):
                means = np.array([im[:, :, c][m].mean() for c in range(3)])
                wb = means[1] / np.maximum(means, 1e-6)
                self._auto_wb = (float(np.clip(wb[0], 0.5, 2.0)), 1.0, float(np.clip(wb[2], 0.5, 2.0)))
        else:
            self._auto_wb = None

        stats_txt = " | ".join(f"{k}: min={v['min']:.1f}, CV={v['cv']:.3f}, 空洞={v['zeros']}" for k, v in res.weight_stats.items())
        psf_prefix = "≥" if res.est_fwhm_method == "theoretical" else "~"
        detail_sfx = f" | BXT PSF {psf_prefix}{res.est_fwhm_px:.2f} px ({res.est_fwhm_detail})"
        keep_note = f", 保留 {res.keep_pct}%" if res.keep_pct > 0 else ""
        self._log(f"Drizzle 重建完成 ({res.used_frames} 帧{keep_note}, {res.scale:.1f}×, {res.out_w}×{res.out_h}): {stats_txt}{detail_sfx}")
        if res.transit_detail_frames:
            self._log(f"已融合 {res.transit_detail_frames} 张清晰帧的亮度细节。")
        self._set_psf_badge(res)
        self.cb_view_mode.setCurrentIndex(0)
        self._refresh_viewer(reset_view=True)
        self._update_button_states()

    def _set_psf_badge(self, res: Optional[DrizzleResult]) -> None:
        tooltip = "PixInsight BlurXTerminator Lunar/Planetary 模式参考 PSF 直径"
        if res is None:
            self.lbl_bxt_badge.setText("BXT PSF 推荐: -")
        elif res.est_fwhm_method == "point_source":
            self.lbl_bxt_badge.setText(f"BXT PSF 推荐: {res.est_fwhm_px:.1f} px (点源实测)")
        elif res.est_fwhm_method == "theoretical":
            self.lbl_bxt_badge.setText(f"BXT PSF 下限: ≥{res.est_fwhm_px:.1f} px (理论)")
        else:
            self.lbl_bxt_badge.setText(f"BXT PSF 推荐: ~{res.est_fwhm_px:.1f} px (外缘 ESF 拟合)")
        self.lbl_bxt_badge.setToolTip(res.est_fwhm_detail if res and res.est_fwhm_detail else tooltip)

    # ---- Frame Scrub & Selection ----
    def _update_keep_labels_and_play(self) -> None:
        pct = self.sl_keep.value()
        self.quality_plot.set_keep_pct(pct)
        if self.dataset is None:
            self.lbl_keep.setText(f"{pct}% (0 帧)")
            return
        n_inc = int(self.dataset.included.sum())
        n_keep = max(1, int(round(n_inc * pct / 100.0))) if n_inc > 0 else 0
        self.lbl_keep.setText(f"{pct}% ({n_keep} 帧)")
        if self.cb_play_filter.currentData() == "top_keep":
            self._rebuild_play_list(keep_current=True)
            self._update_button_states()
            if self.cb_view_mode.currentData() in ("single", "aligned_single", "compare"):
                self._refresh_viewer()

    def _on_keep_changed(self) -> None:
        self._update_keep_labels_and_play()
        if self.align_res is not None and self.chk_auto_kernel.isChecked():
            if self.align_res.lunar_ap is not None:
                self._schedule_lunar_kernel()
            else:
                self._apply_auto_kernel_recommendation()

    # ---- Playback & Blink Bar ----
    def _stop_playback(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
        self.btn_play.setText("▶ 播放")

    def _compute_play_indices(self) -> list[int]:
        if self.dataset is None:
            return []
        mode = self.cb_play_filter.currentData()
        n = len(self.dataset.crops)
        if mode == "all":
            return list(range(n))
        inc = np.where(self.dataset.included)[0]
        if inc.size == 0:
            return []
        if mode == "top_keep":
            pct = self.sl_keep.value()
            n_keep = max(1, int(round(inc.size * pct / 100.0)))
            scores = self.align_res.quality_score if self.align_res is not None else self.dataset.lap_norm
            top_order = np.argsort(scores[inc])[::-1][:n_keep]
            chosen = np.sort(inc[top_order])
            return [int(i) for i in chosen]
        return [int(i) for i in inc]

    def _rebuild_play_list(self, keep_current: bool = True) -> None:
        if self.dataset is None:
            self._stop_playback()
            self._play_indices = []
            self._current_frame_idx = 0
            self.sl_play.blockSignals(True)
            self.sl_play.setRange(0, 0)
            self.sl_play.setValue(0)
            self.sl_play.blockSignals(False)
            self._update_play_controls()
            return

        self._play_indices = self._compute_play_indices()
        if not self._play_indices:
            self._stop_playback()
            self.sl_play.blockSignals(True)
            self.sl_play.setRange(0, 0)
            self.sl_play.setValue(0)
            self.sl_play.blockSignals(False)
            self._update_play_controls()
            return

        if keep_current and self._current_frame_idx in self._play_indices:
            pos = self._play_indices.index(self._current_frame_idx)
        else:
            later = [p for p, orig in enumerate(self._play_indices) if orig >= self._current_frame_idx]
            pos = later[0] if later else 0
            self._current_frame_idx = self._play_indices[pos]

        self.sl_play.blockSignals(True)
        self.sl_play.setRange(0, len(self._play_indices) - 1)
        self.sl_play.setValue(pos)
        self.sl_play.blockSignals(False)
        self._update_play_controls()

    def _update_play_controls(self) -> None:
        if self.dataset is None:
            self.lbl_play_info.setText("未提取帧")
            self.btn_toggle_frame.setText("剔除当前帧")
            return
        k = int(np.clip(self._current_frame_idx, 0, len(self.dataset.crops) - 1))
        inc = bool(self.dataset.included[k])
        if self._play_indices and k in self._play_indices:
            pos = self._play_indices.index(k) + 1
            tot = len(self._play_indices)
            tag = "✓" if inc else "✗"
            self.lbl_play_info.setText(f"{pos}/{tot} (帧#{k + 1}) {tag}")
        else:
            tag = "[已剔除]" if not inc else "[未在列表]"
            self.lbl_play_info.setText(f"-/{len(self._play_indices)} (帧#{k + 1}) {tag}")
        self.btn_toggle_frame.setText("剔除当前帧" if inc else "恢复当前帧")

    def _ensure_frame_preview_mode(self) -> None:
        if self.cb_view_mode.currentData() not in ("single", "aligned_single", "compare"):
            target_mode = "aligned_single" if self.align_res is not None else "single"
            idx_m = self.cb_view_mode.findData(target_mode)
            if idx_m >= 0:
                self.cb_view_mode.blockSignals(True)
                self.cb_view_mode.setCurrentIndex(idx_m)
                self.cb_view_mode.blockSignals(False)

    def _on_play_toggle(self) -> None:
        if self._play_timer.isActive():
            self._stop_playback()
            return
        if not self._play_indices:
            return
        self._ensure_frame_preview_mode()
        interval_ms = int(self.cb_play_fps.currentData() or 100)
        self._play_timer.start(interval_ms)
        self.btn_play.setText("⏸ 暂停")
        self._refresh_viewer()

    def _on_play_tick(self) -> None:
        if not self._play_indices:
            self._stop_playback()
            return
        cur_pos = self.sl_play.value()
        next_pos = (cur_pos + 1) % len(self._play_indices)
        self.sl_play.setValue(next_pos)

    def _on_step_frame(self, delta: int) -> None:
        if not self._play_indices:
            return
        self._ensure_frame_preview_mode()
        cur_pos = (
            self._play_indices.index(self._current_frame_idx)
            if self._current_frame_idx in self._play_indices
            else self.sl_play.value()
        )
        next_pos = (cur_pos + delta) % len(self._play_indices)
        if next_pos == self.sl_play.value():
            self._on_play_scrub(next_pos)
        else:
            self.sl_play.setValue(next_pos)

    def _on_play_scrub(self, pos: int) -> None:
        if self.dataset is None or not self._play_indices:
            self._update_play_controls()
            return
        pos = int(np.clip(pos, 0, len(self._play_indices) - 1))
        self._current_frame_idx = self._play_indices[pos]
        self._update_play_controls()
        self._ensure_frame_preview_mode()
        self._refresh_viewer()

    def _on_play_fps_changed(self) -> None:
        if self._play_timer.isActive():
            interval_ms = int(self.cb_play_fps.currentData() or 100)
            self._play_timer.setInterval(interval_ms)

    def _on_play_filter_changed(self) -> None:
        self._rebuild_play_list(keep_current=True)
        self._update_button_states()
        if self.dataset is not None:
            self._refresh_viewer()

    def _on_toggle_current_frame(self) -> None:
        if self.dataset is None or self._active_worker is not None:
            return
        idx = int(np.clip(self._current_frame_idx, 0, len(self.dataset.crops) - 1))
        cur = bool(self.dataset.included[idx])
        self.dataset.included[idx] = not cur
        self.dataset.exclude_reasons[idx] = "" if not cur else "手动剔除"
        self._after_frame_selection_changed()

    def _on_restore_all_frames(self) -> None:
        if self.dataset is None or self._active_worker is not None:
            return
        self.dataset.included[:] = True
        self.dataset.exclude_reasons = [""] * len(self.dataset.crops)
        self._after_frame_selection_changed()

    def _after_frame_selection_changed(self) -> None:
        assert self.dataset is not None
        if self.align_res is not None and not self.align_res.covers_frames(np.flatnonzero(self.dataset.included)):
            self._clear_alignment()
            self.cb_view_mode.setCurrentIndex(self.cb_view_mode.findData("single"))
            self.lbl_status.setText("已恢复尚未配准的帧，请重新配准")
        self._rebuild_play_list(keep_current=True)
        self._on_keep_changed()
        self._update_button_states()
        q = self.align_res.quality_score if self.align_res is not None else self.dataset.lap_norm
        self.quality_plot.set_data(q, self.dataset.fluxes, self.dataset.included, self.sl_keep.value())
        self._populate_frame_table()
        if self.cb_view_mode.currentData() in ("single", "aligned_single", "compare"):
            self._refresh_viewer()

    def _populate_frame_table(self) -> None:
        if self.dataset is None:
            return
        n = len(self.dataset.crops)
        max_rows = 600
        if n <= max_rows:
            show_idx = np.arange(n)
        else:
            # Show evenly sampled or top/bottom frames so table stays snappy
            show_idx = np.linspace(0, n - 1, max_rows, dtype=int)

        q_vals = self.align_res.quality_score if self.align_res is not None else self.dataset.lap_norm
        self.table_frames.setUpdatesEnabled(False)
        self.table_frames.setRowCount(len(show_idx))
        for row, k in enumerate(show_idx):
            it0 = QTableWidgetItem(str(k + 1))
            it0.setData(Qt.ItemDataRole.UserRole, int(k))
            it1 = QTableWidgetItem(self.dataset.frame_names[k])
            it2 = QTableWidgetItem(f"{self.dataset.fluxes[k]:.0f}")
            it3 = QTableWidgetItem(f"{q_vals[k]:.2f}")
            st_str = "保留" if self.dataset.included[k] else f"剔除 ({self.dataset.exclude_reasons[k] or '手动'})"
            it4 = QTableWidgetItem(st_str)
            self.table_frames.setItem(row, 0, it0)
            self.table_frames.setItem(row, 1, it1)
            self.table_frames.setItem(row, 2, it2)
            self.table_frames.setItem(row, 3, it3)
            self.table_frames.setItem(row, 4, it4)
        self.table_frames.setUpdatesEnabled(True)

    def _on_table_clicked(self, row: int, col: int) -> None:
        if row < 0 or (col == 4 and self._active_worker is not None):
            return
        it = self.table_frames.item(row, 0)
        if it is None or self.dataset is None:
            return
        k = int(it.data(Qt.ItemDataRole.UserRole))
        self._current_frame_idx = k
        if col == 4:
            self._on_toggle_current_frame()
            return
        if k in self._play_indices:
            pos = self._play_indices.index(k)
            self.sl_play.blockSignals(True)
            self.sl_play.setValue(pos)
            self.sl_play.blockSignals(False)
        self._update_play_controls()
        target_mode = "aligned_single" if (self.align_res is not None and self.dataset.included[k]) else "single"
        idx_m = self.cb_view_mode.findData(target_mode)
        if idx_m >= 0 and self.cb_view_mode.currentIndex() != idx_m:
            self.cb_view_mode.setCurrentIndex(idx_m)
        else:
            self._refresh_viewer()

    # ---- Viewer Refresh ----
    def _get_single_frame_0to1(self) -> Optional[np.ndarray]:
        is_color = self.cb_cam_mode.currentData() is True
        pat = self.cb_bayer.currentData()
        if self.dataset is not None:
            k = int(np.clip(self._current_frame_idx, 0, len(self.dataset.crops) - 1))
            if self.dataset.rgb_crops is not None:
                rgb = np.moveaxis(self.dataset.rgb_crops[k], 0, -1).astype(np.float32)
                if self.dataset.rgb_bg_vals is not None:
                    rgb -= self.dataset.rgb_bg_vals[k]
                return np.maximum(rgb, 0.0) / self.dataset.raw_max
            raw = self.dataset.crops[k].astype(np.float64)
            bg = float(np.mean(self.dataset.bg_vals[k]))
            raw = np.maximum(raw - bg, 0.0) / self.dataset.raw_max
            if is_color and raw.ndim == 2:
                return quick_debayer(raw, pat)
            return raw
        if self._preview_raw_frame is not None and self.seq is not None:
            raw = self._preview_raw_frame.astype(np.float64)
            mode = self.cb_target_mode.currentData()
            if mode != "lunar":
                background = np.median(raw, axis=(0, 1))
                raw = np.maximum(raw - background, 0.0)
            raw = raw / self.seq.raw_max
            # A transit needs a sequence to distinguish the target from its background.
            h, w = raw.shape[:2]
            if mode == "planet" and (h > 320 or w > 320):
                original = self._preview_raw_frame
                sensor_plane = original[..., 1] if original.ndim == 3 else original
                regions = find_timestamp_regions(sensor_plane, self.seq.raw_max)
                tracking = raw[..., 1] if raw.ndim == 3 else raw
                py, px = brightest_binned_pixel(tracking, regions)
                y0 = max(0, min(((h - 192) // 2) * 2, ((py - 96) // 2) * 2))
                x0 = max(0, min(((w - 192) // 2) * 2, ((px - 96) // 2) * 2))
                raw = raw[y0 : y0 + 192, x0 : x0 + 192]
            if is_color:
                return quick_debayer(raw, pat)
            return raw
        return None

    def _get_ap_overlay_boxes(self, view_mode: str) -> Optional[list[Tuple[float, float, float, bool]]]:
        if (
            self.dataset is None
            or self.dataset.mode != "lunar"
            or self.align_res is None
            or self.align_res.lunar_ap is None
            or not self.chk_show_aps.isChecked()
        ):
            return None
        lunar = self.align_res.lunar_ap
        cw, ch = float(self.dataset.crop_w), float(self.dataset.crop_h)
        k = int(np.clip(self._current_frame_idx, 0, len(self.dataset.crops) - 1))
        if view_mode == "single":
            dx_f = float(self.align_res.shifts_xy[k, 0] - self.dataset.origins[k, 0]) - (cw / 2.0)
            dy_f = float(self.align_res.shifts_xy[k, 1] - self.dataset.origins[k, 1]) - (ch / 2.0)
        elif view_mode == "aligned_single":
            dx_f, dy_f = 0.0, 0.0
        else:
            return None
        asz = float(lunar.ap_size)
        only_tex = len(lunar.ap_centers) > 300
        return [
            (float(ax + dx_f), float(ay + dy_f), asz, bool(tex))
            for (ax, ay), tex in zip(lunar.ap_centers, lunar.has_texture)
            if (not only_tex) or bool(tex)
        ]

    @staticmethod
    def _shift_preview_subpixel(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """Bilinear subpixel shift of a 2D or 3D preview array, zero-padding out-of-bounds."""
        h, w = img.shape[:2]
        sy = (np.arange(h, dtype=np.float32) - np.float32(dy))[:, None]
        sx = (np.arange(w, dtype=np.float32) - np.float32(dx))[None, :]
        inb = (sy >= 0.0) & (sy < h - 1.0) & (sx >= 0.0) & (sx < w - 1.0)
        y0 = np.clip(np.floor(sy).astype(np.int32), 0, h - 2)
        x0 = np.clip(np.floor(sx).astype(np.int32), 0, w - 2)
        wy = sy - y0
        wx = sx - x0
        img_f = np.asarray(img, dtype=np.float32)
        if img_f.ndim == 3:
            wy = wy[:, :, None]
            wx = wx[:, :, None]
            inb = inb[:, :, None]
        out = (
            (np.float32(1.0) - wy) * (np.float32(1.0) - wx) * img_f[y0, x0]
            + (np.float32(1.0) - wy) * wx * img_f[y0, x0 + 1]
            + wy * (np.float32(1.0) - wx) * img_f[y0 + 1, x0]
            + wy * wx * img_f[y0 + 1, x0 + 1]
        )
        return np.where(inb, out, np.float32(0.0))

    def _get_aligned_single_frame_0to1(self) -> Optional[np.ndarray]:
        sf = self._get_single_frame_0to1()
        if sf is None or self.dataset is None or self.align_res is None:
            return sf
        k = int(np.clip(self._current_frame_idx, 0, len(self.dataset.crops) - 1))
        if self.dataset.static_masks is not None:
            valid = self.dataset.static_masks[k]
            sf = np.where(valid[..., None] if sf.ndim == 3 else valid, sf, 0.0)
        cx_l = float(self.align_res.shifts_xy[k, 0] - self.dataset.origins[k, 0])
        cy_l = float(self.align_res.shifts_xy[k, 1] - self.dataset.origins[k, 1])
        h, w = sf.shape[:2]
        dx = w / 2.0 - cx_l
        dy = h / 2.0 - cy_l
        return self._shift_preview_subpixel(sf, dx, dy)

    @staticmethod
    def _scale_comparison_frame(frame: np.ndarray, scale: float, out_hw: tuple[int, int]) -> np.ndarray:
        height, width = frame.shape[:2]
        out_h, out_w = out_hw
        y = np.floor((np.arange(out_h) + 0.5 - out_h / 2) / scale + height / 2).astype(np.intp)
        x = np.floor((np.arange(out_w) + 0.5 - out_w / 2) / scale + width / 2).astype(np.intp)
        inside = ((y >= 0) & (y < height))[:, None] & ((x >= 0) & (x < width))[None, :]
        result = frame[y.clip(0, height - 1)[:, None], x.clip(0, width - 1)[None, :]]
        result[~inside] = 0
        return result

    def _refresh_viewer(self, *args, reset_view: bool = False) -> None:
        view_mode = self.cb_view_mode.currentData()
        stretch = self.cb_stretch.currentData()
        is_color = bool(self.cb_cam_mode.currentData())
        wb = self._auto_wb if (self.chk_wb.isChecked() and is_color) else None

        if view_mode == "drizzle" and self.drizzle_res is not None:
            raw_f = self.drizzle_res.image_0to1
            u8 = apply_display_stretch(raw_f, self.drizzle_res.is_color, stretch_mode=stretch, wb_rgb=wb)
            self.viewer.canvas.set_image(u8, raw_f, reset_view=reset_view, show_crosshair=False)
        elif view_mode == "weights" and self.drizzle_res is not None:
            wm = self.drizzle_res.weight_map
            w_norm = wm / max(float(wm.max()), 1e-6)
            u8 = np.clip(np.round(w_norm * 255.0), 0, 255).astype(np.uint8)
            self.viewer.canvas.set_image(u8, wm, reset_view=reset_view, show_crosshair=False)
        elif view_mode == "aligned_single":
            sf = self._get_aligned_single_frame_0to1()
            if sf is not None:
                u8 = apply_display_stretch(sf, is_color, stretch_mode=stretch, wb_rgb=wb)
                ap_boxes = self._get_ap_overlay_boxes("aligned_single")
                self.viewer.canvas.set_image(u8, sf, reset_view=reset_view, show_crosshair=(self.align_res is not None), ap_boxes=ap_boxes)
        elif view_mode == "compare" and self.drizzle_res is not None:
            sf = self._get_aligned_single_frame_0to1() if self.align_res is not None else self._get_single_frame_0to1()
            if sf is not None:
                oh = self.drizzle_res.out_h or self.drizzle_res.out_size
                ow = self.drizzle_res.out_w or self.drizzle_res.out_size
                sf_up = self._scale_comparison_frame(sf, self.drizzle_res.scale, (oh, ow))
                u8_s = apply_display_stretch(sf_up, self.drizzle_res.is_color, stretch_mode=stretch, wb_rgb=wb)
                u8_d = apply_display_stretch(self.drizzle_res.image_0to1, self.drizzle_res.is_color, stretch_mode=stretch, wb_rgb=wb)
                if u8_s.ndim == 2:
                    u8_s = np.repeat(u8_s[:, :, None], 3, axis=2)
                if u8_d.ndim == 2:
                    u8_d = np.repeat(u8_d[:, :, None], 3, axis=2)
                border = np.full((oh, 4, 3), 70, dtype=np.uint8)
                comb = np.hstack([u8_s, border, u8_d])
                self.viewer.canvas.set_image(comb, None, reset_view=reset_view, show_crosshair=False)
                return
        else:
            sf = self._get_single_frame_0to1()
            if sf is not None:
                u8 = apply_display_stretch(sf, is_color, stretch_mode=stretch, wb_rgb=wb)
                ap_boxes = self._get_ap_overlay_boxes("single")
                self.viewer.canvas.set_image(u8, sf, reset_view=reset_view, show_crosshair=False, ap_boxes=ap_boxes)

    # ---- Export ----
    def _on_export(self) -> None:
        if self.drizzle_res is None or self.dataset is None:
            return
        res = self.drizzle_res
        source_dir = (
            os.path.dirname(self.dataset.source_path)
            if os.path.isfile(self.dataset.source_path)
            else self.dataset.source_path
        )
        default_dir = self._last_export_dir if os.path.isdir(self._last_export_dir) else source_dir
        source_stem = export_source_stem(self.dataset.source_path)
        mode_tag = "RGBDrizzle" if self.dataset.rgb_crops is not None else "BayerDrizzle" if res.is_color else "MonoDrizzle"
        kern_tag = f"gauss{int(round(res.param * 100)):03d}" if res.kernel == "gaussian" else f"sq{int(round(res.param * 100)):03d}"
        keep_tag = f"_P{res.keep_pct}" if res.keep_pct > 0 else ""
        default_base = f"{source_stem}_{res.scale:.1f}x_{mode_tag}_{kern_tag}{keep_tag}_N{res.used_frames}"
        if res.transit_detail_frames:
            default_base += "_Detail"
        initial_path = os.path.join(default_dir, default_base)

        save_path, selected_filter = QFileDialog.getSaveFileName(
            self, "导出结果文件", initial_path, ";;".join(EXPORT_FILTERS), EXPORT_FILTERS[0],
        )
        if not save_path:
            return
        final_path, fmt = resolve_export_target(save_path, selected_filter)
        if final_path != save_path and os.path.exists(final_path):
            ans = QMessageBox.question(
                self, "覆盖确认", f"文件已存在，是否覆盖？\n{final_path}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        cards = [
            ("SWCREATE", FITS_EXPORT_CREATOR, "Drizzle + Alt-Az Derotation"),
            ("NFRAMES", int(res.used_frames), "Number of stacked frames"),
            ("DRZSCALE", float(res.scale), "Drizzle scale factor"),
            ("DRZKERN", res.kernel.upper(), "Drop kernel"),
            ("DRZPARAM", float(res.param), "Gaussian sigma or square pixfrac"),
        ]
        if res.keep_pct > 0:
            cards.append(("KEEPPCT", int(res.keep_pct), "Keep percentage used for stacking"))
        if res.is_color and self.dataset.rgb_crops is None:
            cards.append(("BAYERIN", self.dataset.bayer_pattern, "Input Bayer pattern (TOP-DOWN display)"))
        if res.transit_detail_frames:
            cards.append(("DRZDET", int(res.transit_detail_frames), "Frames used for luminance detail fusion"))

        directory = os.path.dirname(os.path.abspath(final_path))
        try:
            with tempfile.TemporaryDirectory(dir=directory, prefix=".astrodrizzle-") as staging:
                output = os.path.join(staging, os.path.basename(final_path))
                if fmt == "fits":
                    write_fits_float32(output, res.image_0to1, res.is_color, cards)
                elif fmt == "tiff":
                    write_tiff_uint16(output, res.image_0to1, res.is_color)
                else:
                    wb = self._auto_wb if (self.chk_wb.isChecked() and res.is_color) else None
                    save_preview_png(output, res.image_0to1, res.is_color,
                                     stretch_mode=self.cb_stretch.currentData(), wb_rgb=wb)
                os.replace(output, final_path)
        except Exception as exc:
            message = f"无法保存到 {final_path}\n{exc}"
            self._log(message)
            QMessageBox.warning(self, "导出失败", message)
            return
        self._last_export_dir = directory

        msg = f"已导出:\n{final_path}"
        self._log(msg)
        QMessageBox.information(self, "导出成功", msg)
