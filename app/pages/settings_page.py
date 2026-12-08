from PyQt6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                             QLineEdit, QMessageBox, QSpinBox, QVBoxLayout, QWidget)

from app.widgets.common import button, label
from app.widgets.model_selector import DEVICES, combo
from app.settings_manager import DEFAULTS


class SettingsPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        v = QVBoxLayout(self)
        v.addWidget(label("Settings", "title"))
        form = QFormLayout()
        self.w = {}
        self.w["theme"] = combo([("Dark", "dark"), ("Light", "light")])
        form.addRow("Theme", self.w["theme"])
        for key, text in (("model_dir", "Default model directory"), ("export_dir", "Default export directory"),
                          ("data_dir", "Data / session storage location")):
            self.w[key] = QLineEdit()
            self.w[key].setPlaceholderText("default (inside the app's data folder)")
            row = QHBoxLayout()
            row.addWidget(self.w[key])
            row.addWidget(button("Browse…", lambda k=key: self.browse(k)))
            form.addRow(text, row)
        for key, text in (("confidence", "Default confidence"), ("iou", "Default NMS IoU")):
            s = self.w[key] = QDoubleSpinBox()
            s.setRange(0, 1)
            s.setDecimals(3)
            s.setSingleStep(0.05)
            form.addRow(text, s)
        self.w["device"] = combo(DEVICES)
        form.addRow("Preferred device", self.w["device"])
        for key, text, lo, hi in (("camera_width", "Camera width (0 = camera default)", 0, 7680),
                                  ("camera_height", "Camera height (0 = camera default)", 0, 4320),
                                  ("display_fps", "Max live display FPS", 1, 120)):
            s = self.w[key] = QSpinBox()
            s.setRange(lo, hi)
            form.addRow(text, s)
        self.w["save_prediction_images"] = QCheckBox("Save annotated copies of tested images")
        form.addRow(self.w["save_prediction_images"])
        v.addLayout(form)
        row = QHBoxLayout()
        row.addWidget(button("Save settings", self.save, primary=True))
        row.addWidget(button("Restore defaults", lambda: self.fill(DEFAULTS)))
        row.addStretch()
        v.addLayout(row)
        v.addWidget(label(f"Current data folder: {ctx.data_dir}", "muted", True))
        v.addStretch()
        self.fill(ctx.settings.values)

    def fill(self, values):
        for key, w in self.w.items():
            value = values[key]
            if isinstance(w, QCheckBox):
                w.setChecked(value)
            elif isinstance(w, QLineEdit):
                w.setText(value)
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.setValue(value)
            else:
                w.setCurrentIndex(max(0, w.findData(value)))

    def browse(self, key):
        path = QFileDialog.getExistingDirectory(self, "Select folder", self.w[key].text())
        if path:
            self.w[key].setText(path)

    def save(self):
        old = self.ctx.settings["data_dir"]
        for key, w in self.w.items():
            if isinstance(w, QCheckBox):
                value = w.isChecked()
            elif isinstance(w, QLineEdit):
                value = w.text().strip()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                value = w.value()
            else:
                value = w.currentData()
            self.ctx.settings[key] = value
        try:
            self.ctx.settings.data_dir.mkdir(parents=True, exist_ok=True)
            self.ctx.settings.save()
        except OSError as exc:
            self.ctx.settings["data_dir"] = old
            return self.ctx.error(self, "Settings not saved", exc)
        self.ctx.settings_changed.emit()
        self.ctx.status.emit("Settings saved")
        if self.ctx.settings["data_dir"] != old:
            QMessageBox.information(self, "Restart needed", "The new storage location is used after you "
                                    "restart. Existing history stays in the old folder.")
