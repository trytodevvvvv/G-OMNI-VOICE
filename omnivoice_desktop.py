#!/usr/bin/env python3
"""
OmniVoice Studio (Google Colab GPU Edition)
Desktop GUI Application powered by PySide6 / Qt6.
"""
import os
import sys

# High DPI scaling support
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

# Core GUI components
from omnivoice.gui.styles import APP_STYLE
from omnivoice.gui.main_window import MainWindow
from omnivoice.gui.workflow_widget import WorkflowWidget

# Background Workers (Re-exported for backward compatibility and test suites)
from omnivoice.workers import (
    MultiSpeakerStudioWorker,
    SynthesisWorker,
    SrtSynthesisWorker,
    MultiSpeakerSynthesisWorker,
    VoiceCreateWorker,
    VoicePrepareWorker,
    CrossLingualVoiceWorker,
    MixVoiceWorker,
    ColabPingWorker,
    ColabTestConnectionWorker,
)

# Colab & Kaggle GPU Utilities (Re-exported for backward compatibility)
from omnivoice.utils.colab_client import (
    ColabClient,
    load_colab_run_script,
    COLAB_RUN_SCRIPT,
    load_kaggle_run_script,
    KAGGLE_RUN_SCRIPT,
    get_colab_batch_size,
)


def disable_windows_console_quickedit():
    """Tự động vô hiệu hóa QuickEdit Mode của Windows Console để chống treo app khi người dùng click vào cửa sổ đen."""
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            STD_INPUT_HANDLE = -10
            h_stdin = kernel32.GetStdHandle(STD_INPUT_HANDLE)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(h_stdin, ctypes.byref(mode)):
                ENABLE_QUICK_EDIT_MODE = 0x0040
                ENABLE_EXTENDED_FLAGS = 0x0080
                new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
                kernel32.SetConsoleMode(h_stdin, new_mode)
        except Exception:
            pass


def main():
    disable_windows_console_quickedit()
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
