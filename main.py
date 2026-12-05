#!/usr/bin/env python3
"""Entry point for AstroDrizzle Studio."""

import multiprocessing
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

if getattr(sys, "frozen", False):
    APP_DIR = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from PyQt6.QtWidgets import QApplication
from core import __version__
from ui.main_window import MainWindow
from ui.theme import DARK_STYLESHEET


def main() -> int:
    multiprocessing.freeze_support()

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FluorineZ.AstroDrizzleStudio")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("AstroDrizzle Studio")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("FluorineZ")
    if sys.platform == "win32":
        app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    win = MainWindow()
    win.show()

    # Optional CLI argument: open a FITS directory, SER video, or AVI video on startup.
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        win.load_source(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
