"""Entry point for BAassist desktop GUI."""

from __future__ import annotations

import ctypes
import os
import sys

for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "2")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.gui.main_window import MainWindow


def _set_low_cpu_priority() -> None:
    if os.name != "nt":
        return
    try:
        below_normal = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, below_normal)
    except Exception:
        pass


def main() -> int:
    _set_low_cpu_priority()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("BAassist")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
