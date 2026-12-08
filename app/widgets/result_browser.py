"""Viewer, prediction inspector and manual review for one stored image result."""
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLineEdit, QSplitter,
                             QVBoxLayout, QWidget)

from core.visualization import draw_predictions
from utils.file_utils import safe_name, unique_path
from utils.image_utils import read_image, write_image
from .common import button, label
from .image_viewer import ImageViewer
from .prediction_panel import PredictionPanel

VIEWS = ("Prediction overlay", "Original", "Side-by-side")


class ResultBrowser(QWidget):
    reviewed = pyqtSignal(int)

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.result_id = None
        self.image = None
        self.preds = []
        self.highlight = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        split = QSplitter()
        outer.addWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.view = QComboBox()
        self.view.addItems(VIEWS)
        self.view.currentIndexChanged.connect(lambda *_: self.render())
        bar.addWidget(self.view)
        for text, fn in (("Zoom +", lambda: self._zoom(1.25)), ("Zoom −", lambda: self._zoom(0.8)),
                         ("Fit", self._fit), ("Save annotated…", self.save_annotated)):
            bar.addWidget(button(text, fn))
        bar.addStretch()
        lv.addLayout(bar)
        self.info = label("No image selected", "muted", wrap=True)
        lv.addWidget(self.info)
        views = QHBoxLayout()
        self.original = ImageViewer()
        self.viewer = ImageViewer()
        self.original.hide()
        self.viewer.clicked.connect(self._pick)
        views.addWidget(self.original)
        views.addWidget(self.viewer)
        lv.addLayout(views, 1)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.panel = PredictionPanel()
        self.panel.selected.connect(self._select)
        self.panel.visibility_changed.connect(self.render)
        rv.addWidget(self.panel, 1)
        box = QGroupBox("Manual review (your judgement, not ground truth)")
        bv = QVBoxLayout(box)
        self.state = label("Status: —")
        bv.addWidget(self.state)
        self.note = QLineEdit()
        self.note.setPlaceholderText("Optional review note")
        bv.addWidget(self.note)
        row = QHBoxLayout()
        self.review_buttons = []
        for text, status in (("Correct", "Correct"), ("Incorrect", "Incorrect"),
                             ("Needs Review", "Needs Review"), ("Clear", "Unreviewed")):
            b = button(text, lambda s=status: self.review(s))
            self.review_buttons.append(b)
            row.addWidget(b)
        bv.addLayout(row)
        rv.addWidget(box)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([700, 380])
        self.show_result(None)

    def show_result(self, result_id):
        self.result_id, self.image, self.preds, self.highlight = None, None, [], None
        row = self.ctx.repo.result(result_id) if result_id else None
        for b in self.review_buttons:
            b.setEnabled(bool(row) and not row["error"])
        if not row:
            self.info.setText("No image selected")
            self.state.setText("Status: —")
            self.note.clear()
        else:
            self.result_id = result_id
            self.state.setText(f"Status: {row['review_status']}")
            self.note.setText(row["review_note"])
            path = row["image_path"]
            if row["error"]:
                self.info.setText(f"{path}\nFailed: {row['error']}")
            else:
                try:
                    self.image = read_image(path)
                    if (self.image.shape[1], self.image.shape[0]) != (row["width"], row["height"]):
                        raise ValueError("The file has changed size since it was tested.")
                    self.preds = self.ctx.repo.predictions(result_id)
                    self.info.setText(f"{path}  ·  {row['width']}×{row['height']}  ·  "
                                      f"{row['inference_time'] or 0:.1f} ms inference")
                except Exception as exc:
                    self.image = None
                    self.preds = self.ctx.repo.predictions(result_id)
                    saved = row["prediction_path"]
                    self.info.setText(f"Original unavailable (moved or changed): {path}\n{exc}")
                    if saved and Path(saved).is_file():
                        try:
                            self.image, self.preds = read_image(saved), self.preds
                            self.info.setText(self.info.text() + "\nShowing the saved annotated copy.")
                        except Exception:
                            pass
        self.panel.set_predictions(self.preds)
        self.render()
        self.viewer.fit()
        self.original.fit()

    def render(self):
        mode = self.view.currentText()
        self.original.setVisible(mode == "Side-by-side")
        if self.image is None:
            self.viewer.set_image(None)
            self.original.set_image(None)
            return
        annotated = draw_predictions(self.image, self.preds, self.panel.hidden, self.highlight)
        self.viewer.set_image(self.image if mode == "Original" else annotated)
        if mode == "Side-by-side":
            self.original.set_image(self.image)

    def _zoom(self, factor):
        self.viewer.zoom(factor)
        self.original.zoom(factor)

    def _fit(self):
        self.viewer.fit()
        self.original.fit()

    def _select(self, index):
        self.highlight = index
        self.render()

    def _pick(self, x, y):
        hits = [((p.bbox_xyxy[2] - p.bbox_xyxy[0]) * (p.bbox_xyxy[3] - p.bbox_xyxy[1]), i)
                for i, p in enumerate(self.preds)
                if p.class_id not in self.panel.hidden
                and p.bbox_xyxy[0] <= x <= p.bbox_xyxy[2] and p.bbox_xyxy[1] <= y <= p.bbox_xyxy[3]]
        if hits:
            self.panel.select(min(hits)[1])

    def review(self, status):
        if not self.result_id:
            return
        try:
            self.ctx.repo.set_review(self.result_id, status, self.note.text().strip())
        except Exception as exc:
            return self.ctx.error(self, "Could not save review", exc)
        self.state.setText(f"Status: {status}")
        self.reviewed.emit(self.result_id)
        self.ctx.sessions_changed.emit()

    def save_annotated(self):
        row = self.ctx.repo.result(self.result_id) if self.result_id else None
        if not row or self.image is None:
            return self.ctx.status.emit("Nothing to save")
        default = unique_path(self.ctx.settings.export_dir / f"{safe_name(Path(row['image_path']).stem)}_pred.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save annotated image", str(default),
                                              "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        try:
            original = read_image(row["image_path"])
            write_image(path, draw_predictions(original, self.preds, self.panel.hidden))
            self.ctx.status.emit(f"Saved {path}")
        except Exception as exc:
            self.ctx.error(self, "Save failed", exc)
