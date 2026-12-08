from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QWidget

from app.workers.inference_worker import TaskWorker
from utils.camera_utils import list_cameras, parse_source
from .common import button


class CameraSelector(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.addItem("Camera 0")
        self.combo.setToolTip("Pick a camera, or type a video file path / stream URL")
        layout.addWidget(self.combo, 1)
        self.scan_button = button("Scan", self.scan)
        layout.addWidget(self.scan_button)

    def source(self):
        return parse_source(self.combo.currentText())

    def scan(self):
        self.scan_button.setEnabled(False)
        self.ctx.status.emit("Scanning for cameras…")

        def done(found):
            self.scan_button.setEnabled(True)
            self.combo.clear()
            self.combo.addItems([f"Camera {i}" for i in found])
            self.ctx.status.emit(f"Found {len(found)} camera(s)")

        worker = TaskWorker(list_cameras)
        worker.done.connect(done)
        worker.failed.connect(lambda m: (self.scan_button.setEnabled(True), self.ctx.error(self, "Camera scan", m)))
        self.ctx.start(worker)
