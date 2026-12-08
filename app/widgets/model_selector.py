from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLineEdit,
                             QMessageBox, QPlainTextEdit, QSplitter, QListWidget, QListWidgetItem,
                             QVBoxLayout)

from app.workers.model_loading_worker import ModelLoadingWorker
from core.model_manager import load_class_file
from .common import button, label

DEVICES = [("Auto", "auto"), ("CPU", "cpu"), ("CUDA", "cuda")]


def combo(pairs, current=None):
    c = QComboBox()
    for text, data in pairs:
        c.addItem(text, data)
    if current is not None:
        c.setCurrentIndex(max(0, c.findData(current)))
    return c


def load_model_async(ctx, parent, job, on_done=None):
    """Run a model load in the background; job() performs the load."""
    if not ctx.acquire("Model loading", parent):
        return None

    def done(result):
        ctx.release()
        ctx.models_changed.emit()
        ctx.model_changed.emit()
        if on_done:
            on_done(result)

    def failed(message):
        ctx.release()
        ctx.model_changed.emit()
        ctx.error(parent, "Model could not be loaded", message)

    worker = ModelLoadingWorker(job)
    worker.done.connect(done)
    worker.failed.connect(failed)
    ctx.start(worker)
    return worker


class AddModelDialog(QDialog):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Add model")
        self.setMinimumWidth(560)
        form = QFormLayout(self)
        self.path, self.name, self.classes = QLineEdit(), QLineEdit(), QLineEdit()
        for text, edit, fn in (("Model file", self.path, self.browse),):
            row = QHBoxLayout()
            row.addWidget(edit)
            row.addWidget(button("Browse…", fn))
            form.addRow(text, row)
        form.addRow("Model name", self.name)
        self.task = combo([("Auto-detect", "auto"), ("Object detection", "detect"),
                           ("Instance segmentation", "segment")])
        form.addRow("Task", self.task)
        self.device = combo(DEVICES, ctx.settings["device"])
        form.addRow("Device", self.device)
        self.decoder = combo([("Auto (Ultralytics metadata)", "auto"),
                              ("Raw: [1, 4+classes(+masks), anchors], app runs NMS", "raw"),
                              ("NMS included: [1, N, 6(+masks)]", "nms")])
        form.addRow("ONNX output decoder", self.decoder)
        row = QHBoxLayout()
        row.addWidget(self.classes)
        row.addWidget(button("Browse…", self.browse_classes))
        form.addRow("Class names file (ONNX, optional)", row)
        form.addRow(label("Only load .pt files you trust: they can run code when opened.", "muted", True))
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.ok = button("Validate and add", self.submit, primary=True)
        self.buttons.addButton(self.ok, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select model", str(self.ctx.settings.model_dir),
                                              "Models (*.pt *.onnx)")
        if path:
            self.path.setText(path)
            if not self.name.text():
                self.name.setText(path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0])

    def browse_classes(self):
        path, _ = QFileDialog.getOpenFileName(self, "Class names", "", "Class names (*.txt *.yaml *.yml)")
        if path:
            self.classes.setText(path)

    def submit(self):
        path = self.path.text().strip()
        if not path:
            return QMessageBox.warning(self, "Add model", "Choose a model file first.")
        options = {"task": self.task.currentData(), "device": self.device.currentData(),
                   "decoder": self.decoder.currentData()}
        if self.classes.text().strip():
            try:
                options["class_names"] = load_class_file(self.classes.text().strip())
            except Exception as exc:
                return self.ctx.error(self, "Class names file", exc)
        name = self.name.text().strip()
        self.ok.setEnabled(False)
        self.ok.setText("Validating…")

        def finished(*_):
            self.ok.setEnabled(True)
            self.ok.setText("Validate and add")

        worker = load_model_async(self.ctx, self, lambda: self.ctx.manager.register(name, path, options),
                                  lambda _: self.accept())
        if worker:
            worker.failed.connect(finished)
        else:
            finished()

    def reject(self):
        if self.ctx.busy != "Model loading":
            super().reject()


class ModelManagerDialog(QDialog):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Model manager")
        self.resize(820, 520)
        layout = QVBoxLayout(self)
        split = QSplitter()
        self.list = QListWidget()
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        split.addWidget(self.list)
        split.addWidget(self.details)
        split.setSizes([280, 540])
        layout.addWidget(split, 1)
        row = QHBoxLayout()
        row.addWidget(button("Add model…", lambda: AddModelDialog(ctx, self).exec(), primary=True))
        row.addWidget(button("Load", self.load))
        row.addWidget(button("Unload", self.unload))
        row.addWidget(button("Remove from list", self.remove))
        row.addStretch()
        row.addWidget(button("Close", self.accept))
        layout.addLayout(row)
        self.list.currentItemChanged.connect(lambda *_: self.describe())
        ctx.models_changed.connect(self.refresh)
        ctx.model_changed.connect(self.refresh)
        self.refresh()

    def done(self, code):
        self.ctx.models_changed.disconnect(self.refresh)
        self.ctx.model_changed.disconnect(self.refresh)
        super().done(code)

    def current(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def refresh(self):
        keep = self.current() or self.ctx.manager.active_id
        self.list.clear()
        for m in self.ctx.repo.models():
            active = "  ● loaded" if m["model_id"] == self.ctx.manager.active_id else ""
            item = QListWidgetItem(f"{m['model_name']} ({m['model_format']}){active}")
            item.setData(Qt.ItemDataRole.UserRole, m["model_id"])
            self.list.addItem(item)
            if m["model_id"] == keep:
                self.list.setCurrentItem(item)
        self.describe()

    def describe(self):
        m = self.ctx.repo.model(self.current()) if self.current() else None
        if not m:
            self.details.setPlainText("No model selected. Use 'Add model…' to register one.")
            return
        import json
        names = json.loads(m["class_names"])
        lines = [f"Name: {m['model_name']}", f"Path: {m['model_path']}", f"Format: {m['model_format']}",
                 f"Task: {m['model_task']}", f"Input: {m['input_info']}"]
        if m["model_id"] == self.ctx.manager.active_id:
            info = self.ctx.engine.model.get_model_info()
            lines += [f"Loaded on: {info.device}", info.details]
        lines += ["", f"Classes ({len(names)}):"] + [f"  {k}: {v}" for k, v in names.items()]
        self.details.setPlainText("\n".join(lines))

    def load(self):
        mid = self.current()
        if mid:
            load_model_async(self.ctx, self, lambda: self.ctx.manager.load(mid))

    def unload(self):
        if self.ctx.busy:
            return QMessageBox.information(self, "Busy", f"{self.ctx.busy} is still running.")
        self.ctx.manager.unload()
        self.ctx.model_changed.emit()

    def remove(self):
        mid = self.current()
        if not mid or self.ctx.busy:
            return
        if QMessageBox.question(self, "Remove model", "Remove this model from the list? The file is "
                                "not deleted and past sessions are kept.") == QMessageBox.StandardButton.Yes:
            self.ctx.manager.remove(mid)
            self.ctx.models_changed.emit()
            self.ctx.model_changed.emit()


class ModelSelector(QGroupBox):
    """Model, device and thresholds; used by the testing and evaluation pages."""

    def __init__(self, ctx):
        super().__init__("Model")
        self.ctx = ctx
        g = QGridLayout(self)
        self.models = QComboBox()
        self.models.setMinimumWidth(120)
        self.device = combo(DEVICES, ctx.settings["device"])
        self.conf, self.iou = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, key in ((self.conf, "confidence"), (self.iou, "iou")):
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.05)
            spin.setDecimals(3)
            spin.setValue(ctx.settings[key])
        g.addWidget(self.models, 0, 0, 1, 2)
        g.addWidget(label("Device"), 1, 0)
        g.addWidget(self.device, 1, 1)
        g.addWidget(label("Confidence"), 2, 0)
        g.addWidget(self.conf, 2, 1)
        g.addWidget(label("NMS IoU"), 3, 0)
        g.addWidget(self.iou, 3, 1)
        self.load_button = button("Load", self.load, primary=True)
        self.unload_button = button("Unload", self.unload)
        g.addWidget(self.load_button, 4, 0)
        g.addWidget(self.unload_button, 4, 1)
        g.addWidget(button("Manage models…", lambda: ModelManagerDialog(ctx, self).exec()), 5, 0, 1, 2)
        self.state = label("", "muted", wrap=True)
        g.addWidget(self.state, 6, 0, 1, 2)
        ctx.models_changed.connect(self.refresh)
        ctx.model_changed.connect(self.refresh)
        ctx.busy_changed.connect(self._enable)
        ctx.settings_changed.connect(self.apply_defaults)
        self.refresh()

    def apply_defaults(self):
        self.conf.setValue(self.ctx.settings["confidence"])
        self.iou.setValue(self.ctx.settings["iou"])
        self.device.setCurrentIndex(self.device.findData(self.ctx.settings["device"]))

    def refresh(self):
        keep = self.ctx.manager.active_id or self.models.currentData()
        self.models.clear()
        for m in self.ctx.repo.models():
            self.models.addItem(f"{m['model_name']} ({m['model_format']}, {m['model_task']})", m["model_id"])
        if keep:
            self.models.setCurrentIndex(max(0, self.models.findData(keep)))
        model = self.ctx.engine.model
        if model and self.ctx.manager.active_id:
            self.state.setText(f"Loaded: {self.ctx.repo.model(self.ctx.manager.active_id)['model_name']} "
                               f"on {model.device.upper()}")
        else:
            self.state.setText("No model loaded" if self.models.count() else "No models yet: open Manage models.")
        self._enable()

    def _enable(self):
        free = not self.ctx.busy
        self.load_button.setEnabled(free and self.models.count() > 0)
        self.unload_button.setEnabled(free and self.ctx.engine.model is not None)
        for w in (self.models, self.device, self.conf, self.iou):
            w.setEnabled(free)

    def load(self):
        mid, device = self.models.currentData(), self.device.currentData()
        if mid:
            load_model_async(self.ctx, self, lambda: self.ctx.manager.load(mid, device))

    def unload(self):
        self.ctx.manager.unload()
        self.ctx.model_changed.emit()

    def ready(self) -> bool:
        if self.ctx.engine.model is None:
            QMessageBox.information(self, "No model", "Load a model first.")
            return False
        return True
