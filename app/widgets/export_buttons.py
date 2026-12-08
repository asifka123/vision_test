from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QWidget

from app.workers.inference_worker import TaskWorker
from reporting.csv_exporter import export_csv
from reporting.excel_exporter import export_excel
from reporting.image_exporter import export_annotated
from .common import button


class ExportButtons(QWidget):
    """session_id_getter() returns the session to export, or None."""

    def __init__(self, ctx, session_id_getter):
        super().__init__()
        self.ctx, self.getter = ctx, session_id_getter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for text, kind in (("Export CSV", "csv"), ("Export Excel", "xlsx"), ("Export images", "images")):
            layout.addWidget(button(text, lambda k=kind: self.export(k)))

    def export(self, kind):
        sid = self.getter()
        if not sid:
            return self.ctx.status.emit("No session to export yet")
        folder = QFileDialog.getExistingDirectory(self, "Export to folder", str(self.ctx.settings.export_dir))
        if not folder:
            return
        repo = self.ctx.repo

        def job():
            if kind == "csv":
                return f"CSV saved: {export_csv(repo, sid, f'{folder}/session_{sid:03d}.csv')}"
            if kind == "xlsx":
                return f"Excel saved: {export_excel(repo, sid, f'{folder}/session_{sid:03d}.xlsx')}"
            n, problems = export_annotated(repo, sid, folder)
            extra = f"; {len(problems)} skipped: " + "; ".join(problems[:5]) if problems else ""
            return f"{n} annotated image(s) saved to {folder}{extra}"

        from PyQt6.QtWidgets import QMessageBox
        worker = TaskWorker(job)
        worker.done.connect(lambda m: (self.ctx.status.emit(m), QMessageBox.information(self, "Export", m)))
        worker.failed.connect(lambda m: self.ctx.error(self, "Export failed", m))
        self.ctx.start(worker)
