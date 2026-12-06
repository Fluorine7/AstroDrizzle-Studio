"""QThread background workers with progress reporting and cooperative cancellation."""

from __future__ import annotations

import traceback
from threading import Event
from typing import Callable

from PyQt6.QtCore import QThread, pyqtSignal


class PipelineWorker(QThread):
    progress = pyqtSignal(int, str)
    succeeded = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, fn: Callable, *args, discard_result=None, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._cancelled = Event()
        self._discard_result = discard_result
        self._result = None

    def request_cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def take_result(self):
        result, self._result = self._result, None
        return result

    def discard_result(self) -> None:
        result = self.take_result()
        if result is not None and self._discard_result is not None:
            self._discard_result(result)

    def run(self) -> None:
        try:
            self._result = self._fn(
                *self._args,
                progress_cb=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
                cancel_flag=self.is_cancelled,
                **self._kwargs,
            )
            if self.is_cancelled():
                self.failed.emit("操作已取消")
            else:
                self.succeeded.emit()
        except InterruptedError:
            self.failed.emit("操作已取消")
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc()}")
