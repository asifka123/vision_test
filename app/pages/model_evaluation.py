import numpy as np
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGroupBox, QHBoxLayout, QLineEdit, QScrollArea, QSplitter, QTabWidget,
                             QVBoxLayout, QWidget)

from app.widgets.charts import Chart
from app.widgets.common import button, fill, fmt, label, selected_key, table
from app.widgets.export_buttons import ExportButtons
from app.widgets.metric_cards import MetricGrid
from app.widgets.model_selector import ModelSelector
from app.widgets.progress_widget import ProgressWidget
from app.widgets.result_browser import ResultBrowser
from app.workers.batch_inference_worker import EvaluationWorker
from database.repositories import REVIEW_STATES


class ManualReviewTab(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        v = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.session, self.cls, self.status, self.special = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        self.status.addItems(["Any status", *REVIEW_STATES])
        self.special.addItems(["All images", "No detections", "Multiple detections"])
        self.lo, self.hi = QDoubleSpinBox(), QDoubleSpinBox()
        for s, value in ((self.lo, 0.0), (self.hi, 1.0)):
            s.setRange(0, 1)
            s.setSingleStep(0.05)
            s.setValue(value)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Filename contains…")
        for w in (self.session, self.cls, label("Conf."), self.lo, label("to"), self.hi, self.status,
                  self.special, self.name):
            bar.addWidget(w)
        bar.addWidget(button("Reset", self.reset))
        v.addLayout(bar)
        self.cards = MetricGrid(["Images", "Correct", "Incorrect", "Needs Review", "Unreviewed",
                                 "No detections", "Multiple detections"], columns=7)
        v.addWidget(self.cards)
        v.addWidget(label("Review counts are your manual decisions, not ground-truth metrics.", "muted"))
        split = QSplitter(Qt.Orientation.Vertical)
        top = QSplitter()
        self.images = table(["Image", "Session", "Detections", "Min conf.", "Max conf.", "Review"])
        self.images.itemSelectionChanged.connect(lambda: self.browser.show_result(selected_key(self.images)))
        top.addWidget(self.images)
        tabs = QTabWidget()
        self.class_chart, self.conf_chart = Chart("Class distribution"), Chart("Confidence distribution")
        self.low = table(["Lowest conf.", "Class", "Image"])
        self.high = table(["Highest conf.", "Class", "Image"])
        for t in (self.low, self.high):
            t.itemSelectionChanged.connect(lambda t=t: selected_key(t) and self.browser.show_result(selected_key(t)))
        for w, name in ((self.class_chart, "Classes"), (self.conf_chart, "Confidence"),
                        (self.low, "Lowest"), (self.high, "Highest")):
            tabs.addTab(w, name)
        top.addWidget(tabs)
        top.setSizes([600, 450])
        split.addWidget(top)
        self.browser = ResultBrowser(ctx)
        self.browser.reviewed.connect(self.after_review)
        split.addWidget(self.browser)
        self.browser.setMinimumHeight(420)
        split.setSizes([300, 450])
        v.addWidget(split, 1)
        self.loading = False
        for c in (self.session, self.cls, self.status, self.special):
            c.currentIndexChanged.connect(lambda *_: self.apply())
        for s in (self.lo, self.hi):
            s.valueChanged.connect(lambda *_: self.apply())
        self.name.textChanged.connect(lambda *_: self.apply())

    def refresh(self):
        self.loading = True
        sid, cls = self.session.currentData(), self.cls.currentData()
        self.session.clear()
        self.session.addItem("All sessions", None)
        for s in self.ctx.repo.sessions():
            self.session.addItem(f"#{s['session_id']} {s['session_type']} · {s['model_name']}", s["session_id"])
        self.session.setCurrentIndex(max(0, self.session.findData(sid)))
        self.cls.clear()
        self.cls.addItem("All classes", None)
        for name in sorted({p["class_name"] for p in self.ctx.repo.prediction_rows()}):
            self.cls.addItem(name, name)
        self.cls.setCurrentIndex(max(0, self.cls.findData(cls)))
        self.loading = False
        self.apply()

    def reset(self):
        self.loading = True
        for c in (self.session, self.cls, self.status, self.special):
            c.setCurrentIndex(0)
        self.lo.setValue(0)
        self.hi.setValue(1)
        self.name.clear()
        self.loading = False
        self.apply()

    def apply(self, keep=None):
        if self.loading:
            return
        sid, cls = self.session.currentData(), self.cls.currentData()
        lo, hi = self.lo.value(), self.hi.value()
        status = self.status.currentText() if self.status.currentIndex() else None
        results = [r for r in self.ctx.repo.results(sid, cls, lo, hi, status, self.name.text().strip())
                   if not r["error"]]
        mode = self.special.currentIndex()
        if mode == 1:
            results = [r for r in results if r["prediction_count"] == 0]
        elif mode == 2:
            results = [r for r in results if r["prediction_count"] > 1]
        ids = {r["result_id"] for r in results}
        preds = [p for p in self.ctx.repo.prediction_rows(sid) if p["result_id"] in ids
                 and lo <= p["confidence"] <= hi and (not cls or p["class_name"] == cls)]
        by = {}
        for p in preds:
            by.setdefault(p["result_id"], []).append(p["confidence"])
        self.images.blockSignals(True)
        self.images.clearSelection()
        fill(self.images, [(Path(r["image_path"]).name, r["session_id"], r["prediction_count"],
                            min(by.get(r["result_id"], []), default=None),
                            max(by.get(r["result_id"], []), default=None), r["review_status"])
                           for r in results], keys=[r["result_id"] for r in results])
        self.images.setSortingEnabled(True)
        self.images.blockSignals(False)
        self.cards.set("Images", len(results))
        for state in REVIEW_STATES:
            self.cards.set(state, sum(r["review_status"] == state for r in results))
        self.cards.set("No detections", sum(r["prediction_count"] == 0 for r in results))
        self.cards.set("Multiple detections", sum(r["prediction_count"] > 1 for r in results))
        counts = {}
        for p in preds:
            counts[p["class_name"]] = counts.get(p["class_name"], 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:15]
        self.class_chart.theme = self.conf_chart.theme = self.ctx.settings["theme"]
        self.class_chart.bars([k for k, _ in top], [n for _, n in top])
        hist = np.histogram([p["confidence"] for p in preds], bins=10, range=(0, 1))[0]
        self.conf_chart.bars([f"{i / 10:.1f}" for i in range(10)], hist.tolist() if preds else [])
        ordered = sorted(preds, key=lambda p: p["confidence"])
        for t, rows in ((self.low, ordered[:25]), (self.high, ordered[::-1][:25])):
            t.blockSignals(True)
            t.clearSelection()
            fill(t, [(p["confidence"], p["class_name"], Path(p["image_path"]).name) for p in rows],
                 keys=[p["result_id"] for p in rows])
            t.blockSignals(False)
        if keep not in ids:
            self.browser.show_result(None)

    def after_review(self, result_id):
        self.apply(keep=result_id)


class GroundTruthTab(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.worker = None
        self.session_id = None
        root = QHBoxLayout(self)
        side = QWidget()
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        self.selector = ModelSelector(ctx)
        self.selector.conf.setToolTip("Operating confidence for precision/recall/F1 and the confusion matrix")
        v.addWidget(self.selector)
        box = QGroupBox("Dataset (YOLO labels)")
        form = QFormLayout(box)
        self.images, self.labels, self.yaml = QLineEdit(), QLineEdit(), QLineEdit()
        self.labels.setPlaceholderText("auto: images/ → labels/")
        self.yaml.setPlaceholderText("optional data.yaml with names")
        for text, edit, is_dir in (("Images", self.images, True), ("Labels", self.labels, True),
                                   ("Class YAML", self.yaml, False)):
            row = QHBoxLayout()
            row.addWidget(edit)
            row.addWidget(button("…", lambda e=edit, d=is_dir: self.browse(e, d)))
            form.addRow(text, row)
        self.match, self.collect = QDoubleSpinBox(), QDoubleSpinBox()
        for s, value, lo in ((self.match, 0.5, 0.05), (self.collect, 0.001, 0.0001)):
            s.setDecimals(4)
            s.setRange(lo, 0.95)
            s.setSingleStep(0.05 if value > 0.1 else 0.001)
            s.setValue(value)
        form.addRow("Matching IoU", self.match)
        form.addRow("AP min. confidence", self.collect)
        self.missing = QCheckBox("Images without a label file are background")
        form.addRow(self.missing)
        form.addRow(label("For standard mAP set NMS IoU to 0.7. Unchecked: unlabelled images are skipped.",
                          "muted", True))
        v.addWidget(box)
        row = QHBoxLayout()
        self.run_button = button("Run evaluation", self.run, primary=True)
        self.cancel_button = button("Cancel", self.cancel)
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        v.addLayout(row)
        self.progress = ProgressWidget()
        v.addWidget(self.progress)
        v.addWidget(ExportButtons(ctx, lambda: self.session_id))
        v.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(390)
        root.addWidget(scroll)
        self.report_view = ReportView(ctx)
        root.addWidget(self.report_view, 1)
        ctx.busy_changed.connect(self._enable)
        self._enable()

    def browse(self, edit, is_dir):
        if is_dir:
            dlg = QFileDialog(self, "Select folder", edit.text())
            dlg.setFileMode(QFileDialog.FileMode.Directory)
            dlg.setOption(QFileDialog.Option.DontUseNativeDialog, True)
            dlg.setOption(QFileDialog.Option.ShowDirsOnly, False)
            path = dlg.selectedFiles()[0] if dlg.exec() else ""
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select dataset YAML", "", "YAML (*.yaml *.yml)")
        if path:
            edit.setText(path)

    def run(self):
        images = self.images.text().strip()
        if not Path(images).is_dir():
            return self.ctx.error(self, "Evaluation", "Select an existing images folder.")
        if not self.selector.ready() or not self.ctx.acquire("Evaluation", self):
            return
        config = {"images": images, "labels": self.labels.text().strip(), "data_yaml": self.yaml.text().strip(),
                  "conf": self.selector.conf.value(), "nms_iou": self.selector.iou.value(),
                  "match_iou": self.match.value(), "collect_conf": min(self.collect.value(), self.selector.conf.value()),
                  "missing_as_empty": self.missing.isChecked(),
                  "save_images": self.ctx.settings["save_prediction_images"]}
        w = EvaluationWorker(self.ctx, config)
        w.progress.connect(lambda i, n, p: self.progress.update_progress(i, n, Path(p).name))
        w.completed.connect(self.completed)
        w.failed.connect(lambda m: (self._finish(), self.ctx.error(self, "Evaluation failed", m)))
        self.worker = w
        self.report_view.show_report(None)
        self._enable()
        self.ctx.start(w)

    def completed(self, sid, report):
        self.session_id = sid
        self._finish()
        self.report_view.show_report(report)
        self.progress.text.setText(f"Session {sid} saved" + ("" if report else " (cancelled, no metrics)"))

    def cancel(self):
        if self.worker:
            self.worker.cancel()

    def _finish(self):
        self.worker = None
        self.ctx.release()
        self.ctx.sessions_changed.emit()
        self._enable()

    def _enable(self):
        self.run_button.setEnabled(not self.ctx.busy)
        self.cancel_button.setEnabled(self.worker is not None)


class ReportView(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx, self.report = ctx, None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.kind = QComboBox()
        self.kind.currentIndexChanged.connect(lambda *_: self.draw())
        v.addWidget(self.kind)
        self.cards = MetricGrid(["TP", "FP", "FN", "Precision", "Recall", "F1", "mAP@50", "mAP@50:95",
                                 "Mean matched IoU"], columns=5)
        v.addWidget(self.cards)
        tabs = QTabWidget()
        self.per_class = table(["Class", "GT", "TP", "FP", "FN", "Precision", "Recall", "F1", "AP@50", "AP@50:95"])
        self.confusion = table([""])
        self.curve = Chart("Precision-recall at IoU 0.50 (recall →, precision ↑)")
        self.notes = table(["Setting / problem", "Value"])
        for w, name in ((self.per_class, "Per class"), (self.confusion, "Confusion matrix"),
                        (self.curve, "PR curves"), (self.notes, "Configuration")):
            tabs.addTab(w, name)
        v.addWidget(tabs, 1)
        self.show_report(None)

    def show_report(self, report):
        self.report = report
        self.kind.blockSignals(True)
        self.kind.clear()
        for k in (report or {}).get("metrics", {}):
            self.kind.addItem("Box metrics" if k == "box" else "Mask metrics", k)
        self.kind.blockSignals(False)
        self.draw()

    def draw(self):
        data = self.report["metrics"][self.kind.currentData()] if self.report else None
        for title, card in self.cards.cards.items():
            value = data["overall"][title] if data else None
            card.value.setText(str(value) if isinstance(value, int) else fmt(value, "{:.3f}"))
        self.per_class.setSortingEnabled(False)
        keys = ["class_name", "gt", "tp", "fp", "fn", "precision", "recall", "f1", "ap50", "ap"]
        fill(self.per_class, [[c[k] for k in keys] for c in data["per_class"]] if data else [])
        self.per_class.setSortingEnabled(True)
        self.confusion.clear()
        if data:
            m = np.array(data["confusion"])
            labels = data["confusion_labels"]
            used = [i for i in range(len(labels)) if m[i].any() or m[:, i].any()]
            self.confusion.setColumnCount(len(used) + 1)
            self.confusion.setHorizontalHeaderLabels(["Predicted \\ Actual"] + [labels[i] for i in used])
            fill(self.confusion, [[labels[i]] + [int(m[i, j]) for j in used] for i in used])
        else:
            self.confusion.setRowCount(0)
        self.curve.theme = self.ctx.settings["theme"]
        curves = list(data["curves"].items())[:12] if data else []
        self.curve.lines([(n, c["recall"], c["precision"]) for n, c in curves])
        rows = list(self.report["config"].items()) + [("error", e) for e in self.report["errors"]] \
            if self.report else []
        fill(self.notes, [(k, str(val)) for k, val in rows])


class ModelEvaluationPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        v = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.manual = ManualReviewTab(ctx)
        self.truth = GroundTruthTab(ctx)
        self.tabs.addTab(self.manual, "Manual prediction review")
        self.tabs.addTab(self.truth, "Ground-truth evaluation")
        v.addWidget(self.tabs)

    def refresh(self):
        self.manual.refresh()
