"""QThread background workers with progress reporting and cooperative cancellation."""

from __future__ import annotations

import traceback
from typing import Callable, Optional

from PyQt6.QtCore import QThread, pyqtSignal


class PipelineWorker(QThread):
    progress = pyqtSignal(int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn: Callable, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        try:
            res = self._fn(
                *self._args,
                progress_cb=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
                cancel_flag=self.is_cancelled,
                **self._kwargs,
            )
            if self._cancelled:
                self.failed.emit("操作已取消")
            else:
                self.succeeded.emit(res)
        except InterruptedError:
            self.failed.emit("操作已取消")
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc()}")
