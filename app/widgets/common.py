from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QHeaderView, QLabel, QPushButton, QTableWidget,
                             QTableWidgetItem)


def button(text, slot, primary=False):
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(lambda *_: slot())
    return b


def label(text="", name="", wrap=False):
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
    return t


def fill(t, rows, keys=None):
    """keys: optional per-row value stored on the first cell (UserRole)."""
    t.setSortingEnabled(False)
    t.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem()
            if value is None:
                item.setText("—")
            elif isinstance(value, float):
                item.setData(Qt.ItemDataRole.DisplayRole, round(value, 4))
            elif isinstance(value, int):
                item.setData(Qt.ItemDataRole.DisplayRole, value)
            else:
                item.setText(str(value))
            if c == 0 and keys:
                item.setData(Qt.ItemDataRole.UserRole, keys[r])
            t.setItem(r, c, item)


def selected_key(t):
    rows = t.selectionModel().selectedRows()
    return t.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole) if rows else None


def fmt(value, pattern="{:.1f}"):
    return "—" if value is None else pattern.format(value)
