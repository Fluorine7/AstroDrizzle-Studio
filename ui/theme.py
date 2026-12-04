"""Dark astronomy workstation theme for AstroDrizzle Studio."""

import os
import sys


def get_resource_path(rel_path: str) -> str:
    """Resolve asset paths both when running from source and inside a PyInstaller bundle."""
    if getattr(sys, "frozen", False):
        base_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    else:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, rel_path)


_CHECK_ICON_URL = get_resource_path(os.path.join("ui", "check.png")).replace("\\", "/")

_DARK_STYLESHEET_TEMPLATE = """
QMainWindow, QWidget {
    background-color: #121418;
    color: #E4E7EC;
    font-family: "PingFang SC", "Microsoft YaHei UI", "Segoe UI", "Hiragino Sans GB", "Helvetica Neue", sans-serif;
    font-size: 12px;
}

QGroupBox {
    background-color: #181B22;
    border: 1px solid #2A303D;
    border-radius: 6px;
    margin-top: 8px;
    padding: 8px 9px 7px 9px;
    font-weight: 600;
    color: #D0B68C;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    background-color: #181B22;
    color: #D0B68C;
}

QFrame[role="divider"] {
    background-color: #272D38;
    min-height: 1px;
    max-height: 1px;
    border: none;
    margin: 2px 0;
}

QLabel[role="subhead"] {
    color: #C6B18B;
    font-weight: 600;
    font-size: 11px;
    background: transparent;
}

QLabel[role="hint"] {
    color: #8E98A8;
    font-size: 11px;
    background: transparent;
}

QPushButton {
    background-color: #232833;
    border: 1px solid #343B4B;
    border-radius: 5px;
    padding: 5px 10px;
    color: #E4E7EC;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2C3341;
    border-color: #4A546A;
}

QPushButton:pressed {
    background-color: #1C2029;
}

QPushButton:disabled {
    background-color: #181B22;
    color: #5E6575;
    border-color: #242934;
}

QPushButton[accent="primary"] {
    background-color: #2B4C7E;
    border: 1px solid #3D6CB3;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton[accent="primary"]:hover {
    background-color: #345C99;
}

QPushButton[accent="primary"]:disabled {
    background-color: #1D2736;
    border-color: #263347;
    color: #63738D;
}

QPushButton[accent="gold"] {
    background-color: #6E5835;
    border: 1px solid #9D7F4F;
    color: #FFF8EB;
    font-weight: 600;
}

QPushButton[accent="gold"]:hover {
    background-color: #826941;
}

QPushButton[accent="gold"]:disabled {
    background-color: #2B261E;
    border-color: #3B3429;
    color: #6E6557;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #101216;
    border: 1px solid #2F3542;
    border-radius: 4px;
    padding: 3px 7px;
    color: #E4E7EC;
    min-height: 20px;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #4A546A;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #5AA9E6;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #1A1D24;
    border: 1px solid #343B4B;
    selection-background-color: #2B4C7E;
    color: #E4E7EC;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #2A2F3A;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #5AA9E6;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #D0B68C;
    border: 1px solid #121418;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QCheckBox {
    spacing: 6px;
    color: #D5D9E2;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #5C667A;
    background-color: #14171D;
}

QCheckBox::indicator:checked {
    background-color: #2B4C7E;
    border-color: #5AA9E6;
    image: url(__CHECK_ICON_URL__);
}

QTabWidget::pane {
    border: 1px solid #2A2F3A;
    background-color: #15181E;
    border-radius: 4px;
}

QTabBar::tab {
    background-color: #181B22;
    color: #9CA3B2;
    padding: 6px 14px;
    border: 1px solid #2A2F3A;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #1E232D;
    color: #D0B68C;
    font-weight: 600;
}

QTableWidget {
    background-color: #121418;
    alternate-background-color: #161920;
    gridline-color: #242832;
    border: none;
    color: #D5D9E2;
}

QHeaderView::section {
    background-color: #1A1E26;
    color: #A8B0C0;
    padding: 4px 6px;
    border: none;
    border-right: 1px solid #2A2F3A;
    border-bottom: 1px solid #2A2F3A;
    font-weight: 600;
}

QPlainTextEdit {
    background-color: #0E1014;
    color: #B7C0CE;
    border: none;
    font-family: "SF Mono", "Cascadia Mono", "Consolas", "Menlo", monospace;
    font-size: 11px;
}

QProgressBar {
    background-color: #101216;
    border: 1px solid #2A2F3A;
    border-radius: 4px;
    text-align: center;
    color: #E4E7EC;
    height: 16px;
}

QProgressBar::chunk {
    background-color: #3D6CB3;
    border-radius: 3px;
}

QScrollArea {
    border: none;
    background-color: #121418;
}

QScrollBar:vertical {
    background: #14171D;
    width: 8px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #303644;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QSplitter::handle {
    background-color: #252A34;
}
"""

DARK_STYLESHEET = _DARK_STYLESHEET_TEMPLATE.replace("__CHECK_ICON_URL__", _CHECK_ICON_URL)
