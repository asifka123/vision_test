from PyQt6.QtWidgets import QProgressBar, QVBoxLayout, QWidget

from .common import label


class ProgressWidget(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar()
        self.text = label("Idle", "muted", wrap=True)
        layout.addWidget(self.bar)
        layout.addWidget(self.text)

    def update_progress(self, done, total, message=""):
        self.bar.setMaximum(max(total, 1))
        self.bar.setValue(done)
        self.text.setText(f"Processed {done} · Remaining {total - done}" + (f"\n{message}" if message else ""))
