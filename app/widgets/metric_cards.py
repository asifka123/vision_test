from PyQt6.QtWidgets import QFrame, QGridLayout, QVBoxLayout, QWidget

from .common import label


class MetricCard(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.addWidget(label(title, "muted"))
        self.value = label("—", "value", wrap=True)
        layout.addWidget(self.value)


class MetricGrid(QWidget):
    def __init__(self, titles, columns=5):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        self.cards = {}
        for i, title in enumerate(titles):
            self.cards[title] = MetricCard(title)
            grid.addWidget(self.cards[title], i // columns, i % columns)

    def set(self, title, value):
        self.cards[title].value.setText(str(value))
