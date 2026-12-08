import logging
import threading

from PyQt6.QtCore import QThread, pyqtSignal

from core.session_recorder import SessionRecorder
from utils.image_utils import read_image

log = logging.getLogger(__name__)


class PausableWorker(QThread):
    def __init__(self):
        super().__init__()
        self._resume = threading.Event()
        self._resume.set()
        self._cancel = threading.Event()

    def pause(self):
        self._resume.clear()

    def resume(self):
        self._resume.set()

    def cancel(self):
        self._cancel.set()
        self._resume.set()

    @property
    def paused(self):
        return not self._resume.is_set()

    def checkpoint(self) -> bool:
        self._resume.wait()
        return not self._cancel.is_set()


class BatchInferenceWorker(PausableWorker):
    """Processes images one at a time; only the current image is held in memory."""
    current = pyqtSignal(int, str)
    item_done = pyqtSignal(int, int, int, str)   # index, result_id, detections, error
    completed = pyqtSignal(int, str, int)        # session_id, status, error count
    failed = pyqtSignal(str)

    def __init__(self, ctx, paths, conf, iou, dataset_path=""):
        super().__init__()
        self.ctx, self.paths, self.conf, self.iou = ctx, list(paths), conf, iou
        self.dataset_path = dataset_path

    def run(self):
        recorder = None
        errors = 0
        try:
            recorder = SessionRecorder(
                self.ctx.repo, self.ctx.manager.active_id, "image" if len(self.paths) == 1 else "batch",
                self.ctx.engine.model.device, self.conf, self.iou, self.dataset_path,
                self.ctx.settings["save_prediction_images"])
            status = "completed"
            for i, path in enumerate(self.paths):
                if not self.checkpoint():
                    status = "cancelled"
                    break
                self.current.emit(i, path)
                try:
                    image = read_image(path)
                    result = self.ctx.engine.predict(image, self.conf, self.iou)
                    rid = recorder.add_image(path, image, result)
                    self.item_done.emit(i, rid, len(result.predictions), "")
                except Exception as exc:
                    errors += 1
                    log.warning("Failed on %s: %s", path, exc)
                    recorder.add_error(path, str(exc))
                    self.item_done.emit(i, 0, 0, str(exc))
            recorder.finish(status)
            self.completed.emit(recorder.session_id, status, errors)
        except Exception as exc:
            log.exception("Batch run failed")
            if recorder:
                try:
                    recorder.finish("failed")
                except Exception:
                    log.exception("Could not close the failed session")
            self.failed.emit(str(exc))


class EvaluationWorker(PausableWorker):
    progress = pyqtSignal(int, int, str)
    completed = pyqtSignal(int, object)
    failed = pyqtSignal(str)

    def __init__(self, ctx, config):
        super().__init__()
        self.ctx, self.config = ctx, config

    def run(self):
        from core.evaluation_runner import run_evaluation
        try:
            sid, report = run_evaluation(self.ctx.engine, self.ctx.repo, self.ctx.manager.active_id,
                                         self.config, self.progress.emit, self.checkpoint)
            self.completed.emit(sid, report)
        except Exception as exc:
            log.exception("Evaluation failed")
            self.failed.emit(str(exc))
