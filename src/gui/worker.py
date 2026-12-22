"""QThread background worker for DailyRunner."""

from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal

from ..config import AppConfig
from ..runner import DailyRunner


class DailyWorker(QThread):
    log_signal = Signal(str, str)
    status_signal = Signal(str, str)
    finished_signal = Signal(bool)

    def __init__(self, config: AppConfig, resume_current_only: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.resume_current_only = resume_current_only
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        runner = DailyRunner(
            config=self.config,
            stop_event=self.stop_event,
            on_log=lambda lvl, msg: self.log_signal.emit(lvl, msg),
            on_task_status=lambda tid, st: self.status_signal.emit(tid, st),
            resume_current_only=self.resume_current_only,
        )
        ok = runner.run()
        self.finished_signal.emit(ok)
