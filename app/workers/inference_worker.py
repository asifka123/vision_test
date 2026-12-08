import logging

from PyQt6.QtCore import QThread, pyqtSignal

log = logging.getLogger(__name__)


class TaskWorker(QThread):
    """Runs one callable off the GUI thread."""
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def cancel(self):
        pass

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as exc:
            log.exception("Background task failed")
            self.failed.emit(str(exc))
