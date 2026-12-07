"""
Colab GPU Ping Worker
"""
from PySide6.QtCore import QThread, Signal


class ColabPingWorker(QThread):
    finished = Signal(bool, dict, str)

    def __init__(self, colab_client):
        super().__init__()
        self.colab_client = colab_client

    def run(self):
        try:
            info = self.colab_client.ping(timeout=10)
            self.finished.emit(True, info, "")
        except Exception as e:
            self.finished.emit(False, {}, str(e))


ColabTestConnectionWorker = ColabPingWorker
