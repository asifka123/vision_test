from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QMessageBox, QPlainTextEdit, QSplitter, QTabWidget, QVBoxLayout, QWidget

from app.widgets.charts import Chart
from app.widgets.common import button, fill, fmt, selected_key, table
from app.widgets.export_buttons import ExportButtons
from app.widgets.result_browser import ResultBrowser
from .model_evaluation import ReportView


class TestHistoryPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.opened = None
        v = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.addWidget(button("Open session", self.open_selected, primary=True))
        bar.addWidget(ExportButtons(ctx, lambda: selected_key(self.sessions) or self.opened))
        bar.addWidget(button("Delete…", self.delete))
        bar.addStretch()
        v.addLayout(bar)
        split = QSplitter(Qt.Orientation.Vertical)
        self.sessions = table(["ID", "Started", "Model", "Format", "Mode", "Images", "Predictions",
                               "Avg inference ms", "Avg FPS", "Device", "Status", "Review C / I / N"])
        self.sessions.horizontalHeader().setSortIndicator(0, Qt.SortOrder.DescendingOrder)
        self.sessions.cellDoubleClicked.connect(lambda *_: self.open_selected())
        split.addWidget(self.sessions)
        self.tabs = QTabWidget()
        review = QSplitter()
        self.images = table(["Image", "Detections", "ms", "Review", "File"])
        self.images.itemSelectionChanged.connect(lambda: self.browser.show_result(selected_key(self.images)))
        self.browser = ResultBrowser(ctx)
        self.browser.reviewed.connect(lambda rid: self.open(self.opened, rid))
        review.addWidget(self.images)
        review.addWidget(self.browser)
        review.setSizes([330, 900])
        self.tabs.addTab(review, "Predictions")
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.tabs.addTab(self.summary, "Summary")
        self.timing = Chart("Inference time per stored image (ms)")
        self.tabs.addTab(self.timing, "Performance")
        self.report = ReportView(ctx)
        self.tabs.addTab(self.report, "Ground-truth metrics")
        split.addWidget(self.tabs)
        split.setSizes([230, 520])
        v.addWidget(split, 1)

    def refresh(self):
        keep = selected_key(self.sessions)
        rows = self.ctx.repo.sessions()
        data = []
        for s in rows:
            c = self.ctx.repo.review_counts(s["session_id"])
            data.append((s["session_id"], s["start_time"].replace("T", " "), s["model_name"], s["model_format"],
                         s["session_type"], s["image_count"], s["prediction_count"], s["average_inference_time"],
                         s["average_fps"], s["device"], s["status"],
                         f"{c['Correct']} / {c['Incorrect']} / {c['Needs Review']}"))
        self.sessions.blockSignals(True)
        self.sessions.clearSelection()
        fill(self.sessions, data, keys=[s["session_id"] for s in rows])
        self.sessions.setSortingEnabled(True)
        for r in range(self.sessions.rowCount()):
            if self.sessions.item(r, 0).data(Qt.ItemDataRole.UserRole) == keep:
                self.sessions.selectRow(r)
        self.sessions.blockSignals(False)
        if self.opened and not self.ctx.repo.session(self.opened):
            self.open(None)

    def open_selected(self):
        sid = selected_key(self.sessions)
        if sid:
            self.open(sid)

    def open(self, sid, keep_result=None):
        self.opened = sid
        s = self.ctx.repo.session(sid) if sid else None
        results = self.ctx.repo.results(sid) if s else []
        self.images.blockSignals(True)
        self.images.clearSelection()
        fill(self.images, [(Path(r["image_path"]).name, r["prediction_count"], r["inference_time"],
                            "Error" if r["error"] else r["review_status"],
                            "OK" if Path(r["image_path"]).is_file() else "Missing") for r in results],
             keys=[r["result_id"] for r in results])
        for i, r in enumerate(results):
            if r["result_id"] == keep_result:
                self.images.selectRow(i)
        self.images.blockSignals(False)
        if keep_result is None:
            self.browser.show_result(results[0]["result_id"] if results else None)
            if results:
                self.images.blockSignals(True)
                self.images.selectRow(0)
                self.images.blockSignals(False)
        lines = []
        if s:
            lines = [f"{k.replace('_', ' ').capitalize()}: {s[k] if s[k] is not None else '—'}" for k in s]
            lines += ["", "Manual review:"] + [f"  {k}: {n}" for k, n in self.ctx.repo.review_counts(sid).items()]
            metrics = self.ctx.repo.evaluation(sid)
            if metrics:
                lines += ["", "Ground-truth evaluation:"] + \
                         [f"  {m['metric_name']}: {fmt(m['metric_value'], '{:.4f}')}" for m in metrics]
        self.summary.setPlainText("\n".join(lines))
        times = [r["inference_time"] for r in results if r["inference_time"] is not None]
        self.timing.theme = self.ctx.settings["theme"]
        self.timing.lines([("inference ms", list(range(1, len(times) + 1)), times)] if times else [],
                          x_range=(1, max(2, len(times))), y_range=(0, max(times, default=1) * 1.15))
        if times:
            self.timing.plot(list(range(1, len(times) + 1)), times, pen=None, symbol="o", symbolSize=6)
        self.report.show_report(self.ctx.repo.evaluation_report(sid) if s else None)

    def delete(self):
        sid = selected_key(self.sessions)
        if not sid:
            return
        s = self.ctx.repo.session(sid)
        if s["status"] == "running":
            return QMessageBox.information(self, "Delete", "This session is still running.")
        answer = QMessageBox.question(self, "Delete session", f"Delete session {sid} and its saved "
                                      "predictions and screenshots? Your original images are not touched.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.ctx.repo.delete_session(sid)
        except Exception as exc:
            return self.ctx.error(self, "Delete failed", exc)
        if self.opened == sid:
            self.open(None)
        self.ctx.sessions_changed.emit()
