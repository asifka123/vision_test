"""One capture thread and one inference thread, joined by a single latest-frame slot."""
import logging
import threading
import time

from PyQt6.QtCore import QThread, pyqtSignal

from core.performance_monitor import PerformanceMonitor
from utils.camera_utils import open_capture

log = logging.getLogger(__name__)


class LatestFrame:
    """Holds at most one frame; older unprocessed frames are dropped."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None
        self._seq = 0

    def put(self, frame):
        with self._cond:
            self._seq += 1
            self._item = (self._seq, frame)
            self._cond.notify_all()

    def get_newer(self, seq, timeout=0.1):
        with self._cond:
            self._cond.wait_for(lambda: self._item and self._item[0] > seq, timeout)
            return self._item if self._item and self._item[0] > seq else None


class CameraWorker(QThread):
    connected = pyqtSignal(int, int)
    disconnected = pyqtSignal(str)

    def __init__(self, source, width=0, height=0):
        super().__init__()
        self.source, self.width, self.height = source, width, height
        self.slot = LatestFrame()
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        cap = None
        try:
            cap = open_capture(self.source, self.width, self.height)
            if not cap.isOpened():
                self.disconnected.emit(f"Could not open camera/source '{self.source}'. It may be "
                                       "missing or in use by another program.")
                return
            # Video files are paced at their own frame rate, like a camera.
            delay = 0.0
            if isinstance(self.source, str):
                fps = cap.get(5)
                delay = 1.0 / fps if 0 < fps <= 240 else 1 / 30
            failures, first = 0, True
            while not self._stop.is_set():
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures >= 30 or isinstance(self.source, str):
                        self.disconnected.emit("Video source ended." if isinstance(self.source, str)
                                               else "Camera disconnected (no frames received).")
                        break
                    self._stop.wait(0.05)
                    continue
                failures = 0
                if first:
                    self.connected.emit(frame.shape[1], frame.shape[0])
                    first = False
                self.slot.put(frame)
                if delay:
                    self._stop.wait(max(0.0, delay - (time.perf_counter() - started)))
        except Exception as exc:
            log.exception("Camera thread failed")
            self.disconnected.emit(f"Camera error: {exc}")
        finally:
            if cap is not None:
                cap.release()


class LiveInferenceWorker(QThread):
    frame_ready = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, engine, slot, conf, iou, display_fps=30, roi=None):
        super().__init__()
        self.engine, self.slot, self.conf, self.iou = engine, slot, conf, iou
        self.roi = roi
        self.interval = 1.0 / max(1, display_fps)
        self.monitor = PerformanceMonitor()
        self.paused = False
        self.recording = None  # a PerformanceMonitor while a session is being recorded
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._pending = False

    def cancel(self):
        self._stop.set()

    def take(self):
        """GUI side: newest (frame, result, metrics). Only one display signal is ever queued."""
        with self._lock:
            self._pending = False
            return self._latest

    def run(self):
        seq, last_emit, errors, was_paused = 0, 0.0, 0, False
        while not self._stop.is_set():
            if self.paused:
                was_paused = True
                self._stop.wait(0.05)
                continue
            if was_paused:
                self.monitor.break_timeline()
                if self.recording:
                    self.recording.break_timeline()
                was_paused = False
            item = self.slot.get_newer(seq)
            if item is None:
                continue
            seq, frame = item
            try:
                offset_x = offset_y = 0
                source = frame
                roi = self.roi
                if roi:
                    h, w = frame.shape[:2]
                    x0 = max(0, min(w - 1, int(round(roi[0] * w))))
                    y0 = max(0, min(h - 1, int(round(roi[1] * h))))
                    x1 = max(x0 + 1, min(w, int(round(roi[2] * w))))
                    y1 = max(y0 + 1, min(h, int(round(roi[3] * h))))
                    offset_x, offset_y = x0, y0
                    source = frame[y0:y1, x0:x1]
                result = self.engine.predict(source, self.conf, self.iou)
                if roi:
                    for pred in result.predictions:
                        pred.bbox_xyxy = tuple(v + (offset_x if i % 2 == 0 else offset_y)
                                               for i, v in enumerate(pred.bbox_xyxy))
                        mask = pred.segmentation_mask
                        if mask is not None:
                            mask.x += offset_x
                            mask.y += offset_y
                            mask.full_shape = frame.shape[:2]
                errors = 0
            except Exception as exc:
                errors += 1
                log.warning("Live inference failed: %s", exc)
                if errors >= 5:
                    self.failed.emit(f"Inference keeps failing: {exc}")
                    break
                continue
            times = (result.preprocess_ms, result.inference_ms, result.postprocess_ms)
            self.monitor.add(*times)
            recording = self.recording
            if recording:
                recording.add(*times)
            now = time.perf_counter()
            with self._lock:
                self._latest = (frame, result, self.monitor.snapshot())
                emit = not self._pending and now - last_emit >= self.interval
                if emit:
                    self._pending, last_emit = True, now
            if emit:
                self.frame_ready.emit()
