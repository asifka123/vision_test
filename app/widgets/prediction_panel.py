from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPixmap, QIcon
from PyQt6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from core.visualization import class_color
from .common import fill, label, selected_key, table


class PredictionPanel(QWidget):
    """Detection list plus per-class visibility checkboxes."""
    selected = pyqtSignal(object)   # prediction index or None
    visibility_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.hidden = set()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(label("Visible classes", "muted"))
        self.classes = QListWidget()
        self.classes.setMaximumHeight(120)
        self.classes.itemChanged.connect(self._toggle)
        layout.addWidget(self.classes)
        self.count = label("Detections: 0")
        layout.addWidget(self.count)
        self.table = table(["ID", "Class ID", "Class", "Conf.", "x1, y1, x2, y2", "Mask"])
        self.table.itemSelectionChanged.connect(lambda: self.selected.emit(selected_key(self.table)))
        layout.addWidget(self.table, 1)
        self.predictions = []

    def set_predictions(self, preds):
        self.predictions = preds
        self.classes.blockSignals(True)
        self.classes.clear()
        for cid, name in sorted({(p.class_id, p.class_name) for p in preds}):
            b, g, r = class_color(cid)
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(r, g, b))
            item = QListWidgetItem(QIcon(swatch), f"{name} ({sum(p.class_id == cid for p in preds)})")
            item.setData(Qt.ItemDataRole.UserRole, cid)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked if cid in self.hidden else Qt.CheckState.Checked)
            self.classes.addItem(item)
        self.classes.blockSignals(False)
        self._rows()

    def _rows(self):
        shown = [(i, p) for i, p in enumerate(self.predictions) if p.class_id not in self.hidden]
        self.count.setText(f"Detections: {len(self.predictions)} (shown: {len(shown)})")
        self.table.blockSignals(True)
        self.table.clearSelection()
        fill(self.table, [(i + 1, p.class_id, p.class_name, p.confidence,
                           ", ".join(f"{v:.0f}" for v in p.bbox_xyxy),
                           "Yes" if p.segmentation_mask is not None else "No") for i, p in shown],
             keys=[i for i, _ in shown])
        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)

    def _toggle(self, item):
        cid = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.hidden.discard(cid)
        else:
            self.hidden.add(cid)
        self._rows()
        self.selected.emit(None)
        self.visibility_changed.emit()

    def select(self, index):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(Qt.ItemDataRole.UserRole) == index:
                self.table.selectRow(row)
                return
