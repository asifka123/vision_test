import json
from datetime import datetime

from PyQt6.QtWidgets import QGroupBox, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from app.widgets.camera_selector import CameraSelector
from app.widgets.common import button, label
from app.widgets.export_buttons import ExportButtons
from app.widgets.image_viewer import ImageViewer
from app.widgets.model_selector import ModelSelector
from app.widgets.performance_panel import PerformancePanel
from app.workers.camera_worker import CameraWorker, LiveInferenceWorker
from core.session_recorder import SessionRecorder
from core.visualization import draw_predictions
from utils.file_utils import unique_path
from utils.image_utils import write_image
from PyQt6.QtCore import QTimer


class LiveTestingPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.camera = None
        self.infer = None
        self.recorder = None
        self.session_id = None
        self.current = None        # (frame, result) on screen
        self.preview_seq = 0
        self.roi = None

        root = QHBoxLayout(self)
        side = QWidget()
        side.setFixedWidth(330)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        self.selector = ModelSelector(ctx)
        v.addWidget(self.selector)
        box = QGroupBox("Camera")
        g = QGridLayout(box)
        self.cameras = CameraSelector(ctx)
        g.addWidget(self.cameras, 0, 0, 1, 2)
        self.connect_button = button("Connect", self.connect_camera)
        self.disconnect_button = button("Disconnect", self.disconnect_camera)
        self.start_button = button("Start testing", self.start_testing, primary=True)
        self.stop_button = button("Stop", self.stop_testing)
        self.pause_button = button("Pause", self.toggle_pause)
        self.shot_button = button("Screenshot", self.screenshot)
        self.save_button = button("Save prediction", self.save_prediction)
        self.record_button = button("Record session", self.toggle_record)
        self.roi_button = button("Draw ROI", self.toggle_roi)
        self.clear_roi_button = button("Clear ROI", self.clear_roi)
        for i, b in enumerate((self.connect_button, self.disconnect_button, self.start_button,
                               self.stop_button, self.pause_button, self.shot_button,
                               self.save_button, self.record_button, self.roi_button,
                               self.clear_roi_button)):
            g.addWidget(b, 1 + i // 2, i % 2)
        self.state = label("● Not connected", "muted", wrap=True)
        g.addWidget(self.state, 6, 0, 1, 2)
        v.addWidget(box)
        self.panel = PerformancePanel()
        v.addWidget(self.panel)
        v.addWidget(ExportButtons(ctx, lambda: None if self.recorder else self.session_id))
        v.addStretch()
        from PyQt6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(350)
        root.addWidget(scroll)
        self.viewer = ImageViewer()
        self.viewer.roi_changed.connect(self._roi_changed)
        root.addWidget(self.viewer, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.preview)
        self._enable()

    # ---- camera
    def connect_camera(self):
        if self.camera:
            return
        s = self.ctx.settings
        cam = CameraWorker(self.cameras.source(), s["camera_width"], s["camera_height"])
        cam.connected.connect(lambda w, h, c=cam: self.on_connected(c, w, h))
        cam.disconnected.connect(lambda m, c=cam: self.on_lost(c, m))
        self.camera, self.preview_seq = cam, 0
        self.state.setText("● Connecting…")
        self.ctx.start(cam)
        self.timer.start(int(1000 / max(1, s["display_fps"])))
        self._enable()

    def on_connected(self, cam, w, h):
        if cam is self.camera:
            self.state.setText("● Connected")
            self.panel.set("Camera resolution", f"{w}×{h}")

    def on_lost(self, cam, message):
        if cam is self.camera:
            self.disconnect_camera()
            self.state.setText(f"● {message}")
            self.ctx.status.emit(message)

    def disconnect_camera(self):
        self.stop_testing()
        self.timer.stop()
        cam, self.camera = self.camera, None
        if cam:
            cam.cancel()
            cam.wait(5000)
        self.state.setText("● Not connected")
        self._enable()

    def preview(self):
        """Raw feed while no inference is running."""
        if self.camera and not self.infer:
            item = self.camera.slot.get_newer(self.preview_seq, timeout=0)
            if item:
                self.preview_seq = item[0]
                self.current = None
                self.viewer.set_image(item[1])

    # ---- inference
    def start_testing(self):
        if not self.camera:
            self.connect_camera()
        if self.infer or not self.selector.ready() or not self.ctx.acquire("Live testing", self):
            return
        w = LiveInferenceWorker(self.ctx.engine, self.camera.slot, self.selector.conf.value(),
                                self.selector.iou.value(), self.ctx.settings["display_fps"], self.roi)
        w.frame_ready.connect(lambda wk=w: self.show_frame(wk))
        w.failed.connect(lambda m: (self.stop_testing(), self.ctx.error(self, "Live testing stopped", m)))
        self.infer = w
        row = self.ctx.repo.model(self.ctx.manager.active_id)
        self.panel.set("Model", row["model_name"])
        self.panel.set("Device", self.ctx.engine.model.device.upper())
        self.ctx.start(w)
        self._enable()

    def show_frame(self, worker):
        if worker is not self.infer:
            return
        item = worker.take()
        if not item:
            return
        frame, result, metrics = item
        self.current = (frame, result)
        self.viewer.set_image(draw_predictions(frame, result.predictions))
        self.panel.update_metrics(metrics, len(result.predictions))

    def stop_testing(self):
        w = self.infer
        if not w:
            return
        w.cancel()
        w.wait()
        self.finish_recording()
        self.infer = None
        self.ctx.release()
        self._enable()

    def toggle_pause(self):
        if self.infer:
            self.infer.paused = not self.infer.paused
            self.pause_button.setText("Resume" if self.infer.paused else "Pause")

    def toggle_roi(self):
        enabled = not self.viewer._roi_mode
        self.viewer.set_roi_mode(enabled)
        self.roi_button.setText("Cancel ROI" if enabled else "Draw ROI")
        if enabled:
            self.ctx.status.emit("Drag on the live image to select the inference region")

    def _roi_changed(self, rect):
        if rect is None:
            self.roi = None
        else:
            frame = self.current[0] if self.current else None
            if frame is None and self.camera:
                item = self.camera.slot.get_newer(0, timeout=0)
                frame = item[1] if item else None
            if frame is None:
                return
            h, w = frame.shape[:2]
            self.roi = (rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h)
        if self.infer:
            self.infer.roi = self.roi
        if self.viewer._roi_mode and rect is not None:
            self.viewer.set_roi_mode(False)
            self.roi_button.setText("Draw ROI")
        self._enable()

    def clear_roi(self):
        self.roi = None
        self.viewer.clear_roi()
        self.viewer.set_roi_mode(False)
        self.roi_button.setText("Draw ROI")
        self._enable()

    # ---- saving
    def screenshot(self):
        if self.current:
            image = draw_predictions(self.current[0], self.current[1].predictions)
        else:
            item = self.camera.slot.get_newer(0, 0) if self.camera else None
            if not item:
                return self.ctx.status.emit("No frame to capture")
            image = item[1]
        folder = (self.recorder.folder if self.recorder else self.ctx.settings.export_dir) / "screenshots"
        path = unique_path(folder / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png")
        try:
            write_image(path, image)
            self.ctx.status.emit(f"Screenshot saved: {path}")
        except Exception as exc:
            self.ctx.error(self, "Screenshot failed", exc)

    def save_prediction(self):
        """Stores the current frame in the recording, or as a one-frame live session."""
        if not self.current:
            return self.ctx.status.emit("No prediction to save yet")
        frame, result = self.current
        try:
            rec = self.recorder or self._new_recorder()
            rec.add_frame(frame, result, f"capture_{datetime.now():%H%M%S}")
            if rec is not self.recorder:
                rec.finish()
                self.session_id = rec.session_id
            self.ctx.status.emit(f"Prediction saved in session {rec.session_id}")
            self.ctx.sessions_changed.emit()
        except Exception as exc:
            self.ctx.error(self, "Save failed", exc)

    def _new_recorder(self):
        source = self.cameras.source()
        return SessionRecorder(self.ctx.repo, self.ctx.manager.active_id, "live",
                               self.ctx.engine.model.device, self.infer.conf if self.infer else self.selector.conf.value(),
                               self.infer.iou if self.infer else self.selector.iou.value(),
                               f"camera {source}" if isinstance(source, int) else str(source))

    def toggle_record(self):
        if self.recorder:
            self.finish_recording()
        elif self.infer:
            try:
                self.recorder = self._new_recorder()
            except Exception as exc:
                return self.ctx.error(self, "Recording failed", exc)
            from core.performance_monitor import PerformanceMonitor
            self.infer.recording = PerformanceMonitor()
            self.record_button.setText("Stop recording")
            self.ctx.status.emit(f"Recording session {self.recorder.session_id}")
        self._enable()

    def finish_recording(self):
        rec, self.recorder = self.recorder, None
        if not rec:
            return
        monitor, self.infer.recording = self.infer.recording, None
        m = monitor.snapshot()
        try:
            rec.finish(average_fps=m["avg_fps"] or None, average_inference=m["avg_inference_ms"],
                       frames=m["frames"])
            summary = {"frames_processed": m["frames"], "average_fps": m["avg_fps"],
                       "average_inference_ms": m["avg_inference_ms"]}
            (rec.folder / "live_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
            self.session_id = rec.session_id
            self.ctx.status.emit(f"Session {rec.session_id} saved ({m['frames']} frames)")
        except Exception as exc:
            self.ctx.error(self, "Could not finish recording", exc)
        self.record_button.setText("Record session")
        self.ctx.sessions_changed.emit()

    def _enable(self):
        cam, run = self.camera is not None, self.infer is not None
        self.connect_button.setEnabled(not cam)
        self.disconnect_button.setEnabled(cam)
        self.start_button.setEnabled(not run)
        self.stop_button.setEnabled(run)
        self.pause_button.setEnabled(run)
        self.record_button.setEnabled(run)
        self.save_button.setEnabled(run)
        self.shot_button.setEnabled(cam)
        self.roi_button.setEnabled(cam)
        self.clear_roi_button.setEnabled(cam and self.roi is not None)
        if not run:
            self.pause_button.setText("Pause")
            self.record_button.setText("Record session")

    def shutdown(self):
        self.disconnect_camera()
