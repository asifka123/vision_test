"""Shared application state handed to every page."""
import logging

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox

from core.inference_engine import InferenceEngine
from core.model_manager import ModelManager
from database.db_manager import DatabaseManager
from database.repositories import Repository
from utils.logger import setup_logging

log = logging.getLogger(__name__)


class AppContext(QObject):
    models_changed = pyqtSignal()
    model_changed = pyqtSignal()
    sessions_changed = pyqtSignal()
    busy_changed = pyqtSignal()
    settings_changed = pyqtSignal()
    status = pyqtSignal(str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        data = settings.data_dir
        for sub in ("models", "sessions", "exports", "database", "logs"):
            (data / sub).mkdir(parents=True, exist_ok=True)
        setup_logging(data / "logs")
        self.data_dir = data
        self.repo = Repository(DatabaseManager(data / "database" / "history.db"), data)
        self.repo.recover_interrupted()
        self.engine = InferenceEngine()
        self.manager = ModelManager(self.engine, self.repo)
        self.busy = ""
        self.workers = set()

    def acquire(self, task, parent=None) -> bool:
        """Only one model-using task runs at a time."""
        if self.busy:
            QMessageBox.information(parent, "Busy", f"Please wait: {self.busy} is still running.")
            return False
        self.busy = task
        self.busy_changed.emit()
        self.status.emit(f"{task} running")
        return True

    def release(self):
        self.busy = ""
        self.busy_changed.emit()
        self.status.emit("Ready")

    def start(self, worker):
        """Keep a reference to a thread until it has fully stopped."""
        self.workers.add(worker)
        worker.finished.connect(lambda: self.workers.discard(worker))
        worker.start()

    def shutdown(self):
        for w in list(self.workers):
            w.cancel()
        for w in list(self.workers):
            w.wait()  # never destroy a running thread
        self.manager.unload()

    def error(self, parent, title, message):
        log.error("%s: %s", title, message)
        QMessageBox.critical(parent, title, str(message))
