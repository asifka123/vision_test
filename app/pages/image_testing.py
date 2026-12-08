from pathlib import Path

from PyQt6.QtWidgets import (QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QSplitter,
                             QVBoxLayout, QWidget)

from app.widgets.common import button, label
from app.widgets.export_buttons import ExportButtons
from app.widgets.model_selector import ModelSelector
from app.widgets.progress_widget import ProgressWidget
from app.widgets.result_browser import ResultBrowser
from app.workers.batch_inference_worker import BatchInferenceWorker
from utils.file_utils import IMAGE_EXTENSIONS, discover_images, is_image
from utils.image_utils import read_image

FILTER = "Images (" + " ".join(f"*{e}" for e in sorted(IMAGE_EXTENSIONS)) + ")"


class ImageTestingPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.paths, self.results = [], {}
        self.folder = ""
        self.worker = None
        self.session_id = None
        self.setAcceptDrops(True)

        root = QHBoxLayout(self)
        split = QSplitter()
        root.addWidget(split)
        side = QWidget()
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        self.selector = ModelSelector(ctx)
        v.addWidget(self.selector)
        row = QHBoxLayout()
        row.addWidget(button("Add images…", self.open_images))
        row.addWidget(button("Add folder…", self.open_folder))
        row.addWidget(button("Clear", self.clear))
        v.addLayout(row)
        self.count = label("Drop images or folders here", "muted")
        v.addWidget(self.count)
        self.files = QListWidget()
        self.files.currentRowChanged.connect(self.show_row)
        v.addWidget(self.files, 1)
        row = QHBoxLayout()
        self.run_one = button("Run selected", self.run_selected)
        self.run_all = button("Run all", lambda: self.start(range(len(self.paths))), primary=True)
        row.addWidget(self.run_one)
        row.addWidget(self.run_all)
        v.addLayout(row)
        row = QHBoxLayout()
        self.pause_button = button("Pause", self.toggle_pause)
        self.cancel_button = button("Cancel", self.cancel)
        row.addWidget(self.pause_button)
        row.addWidget(self.cancel_button)
        v.addLayout(row)
        self.progress = ProgressWidget()
        v.addWidget(self.progress)
        v.addWidget(ExportButtons(ctx, lambda: self.session_id))
        split.addWidget(side)
        self.browser = ResultBrowser(ctx)
        split.addWidget(self.browser)
        split.setStretchFactor(1, 1)
        split.setSizes([320, 1000])
        ctx.busy_changed.connect(self._enable)
        self._enable()

    # ---- inputs
    def open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select images", "", FILTER)
        self.add_paths(paths)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select image folder")
        if folder:
            self.add_paths([folder])

    def add_paths(self, paths):
        if self.worker or not paths:
            return
        new, rejected = [], []
        for p in paths:
            if Path(p).is_dir():
                found = discover_images(p)
                self.folder = str(p)
                new += found
                if not found:
                    rejected.append(f"{p} (no supported images)")
            elif is_image(p):
                new.append(str(p))
            else:
                rejected.append(Path(p).name)
        known = set(self.paths)
        for p in dict.fromkeys(new):
            if p not in known:
                self.paths.append(p)
                item = QListWidgetItem(Path(p).name)
                item.setToolTip(p)
                self.files.addItem(item)
        self.count.setText(f"{len(self.paths)} image(s)")
        if rejected:
            self.ctx.status.emit("Skipped unsupported: " + ", ".join(rejected[:5]))
        if self.files.currentRow() < 0 and self.paths:
            self.files.setCurrentRow(0)
        self._enable()

    def clear(self):
        if self.worker:
            return
        self.files.clear()
        self.paths, self.results, self.folder = [], {}, ""
        self.count.setText("Drop images or folders here")
        self.browser.show_result(None)
        self._enable()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def show_row(self, row):
        if row < 0 or row >= len(self.paths):
            return
        if row in self.results:
            self.browser.show_result(self.results[row])
            return
        self.browser.show_result(None)
        try:
            self.browser.image = read_image(self.paths[row])
            self.browser.info.setText(f"{self.paths[row]}  ·  not tested yet")
            self.browser.render()
            self.browser.viewer.fit()
        except Exception as exc:
            self.browser.info.setText(str(exc))

    # ---- running
    def run_selected(self):
        if self.files.currentRow() >= 0:
            self.start([self.files.currentRow()])

    def start(self, rows):
        rows = list(rows)
        if not rows or not self.selector.ready() or not self.ctx.acquire("Image testing", self):
            return
        self.rows = rows
        paths = [self.paths[r] for r in rows]
        dataset = self.folder if self.folder else str(Path(paths[0]).parent)
        w = BatchInferenceWorker(self.ctx, paths, self.selector.conf.value(), self.selector.iou.value(), dataset)
        w.current.connect(lambda i, p: self.progress.update_progress(i, len(paths), f"Current: {Path(p).name}"))
        w.item_done.connect(self.item_done)
        w.completed.connect(self.completed)
        w.failed.connect(self.failed)
        self.worker = w
        self.done_count = 0
        self.progress.update_progress(0, len(paths))
        self._enable()
        self.ctx.start(w)

    def item_done(self, i, result_id, detections, error):
        row = self.rows[i]
        self.done_count = i + 1
        name = Path(self.paths[row]).name
        if error:
            self.files.item(row).setText(f"✖ {name} (error)")
            self.files.item(row).setToolTip(error)
            self.results.pop(row, None)
        else:
            self.results[row] = result_id
            self.files.item(row).setText(f"✔ {name} ({detections})")
        self.progress.update_progress(self.done_count, len(self.rows), name)
        if row == self.files.currentRow() or len(self.rows) > 1:
            self.files.setCurrentRow(row)
            self.show_row(row)

    def completed(self, session_id, status, errors):
        self.session_id = session_id
        self._finish()
        self.progress.text.setText(f"Session {session_id} {status}: {self.done_count}/{len(self.rows)} "
                                   f"processed, {errors} error(s)")

    def failed(self, message):
        self._finish()
        self.ctx.error(self, "Inference run failed", message)

    def _finish(self):
        self.worker = None
        self.ctx.release()
        self.ctx.sessions_changed.emit()
        self._enable()

    def toggle_pause(self):
        if self.worker:
            if self.worker.paused:
                self.worker.resume()
            else:
                self.worker.pause()
            self.pause_button.setText("Resume" if self.worker.paused else "Pause")

    def cancel(self):
        if self.worker:
            self.worker.cancel()

    def _enable(self):
        free = not self.ctx.busy and bool(self.paths)
        self.run_one.setEnabled(free)
        self.run_all.setEnabled(free)
        self.pause_button.setEnabled(self.worker is not None)
        self.cancel_button.setEnabled(self.worker is not None)
        if self.worker is None:
            self.pause_button.setText("Pause")
