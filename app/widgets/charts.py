import pyqtgraph as pg

from app.styles import palette


class Chart(pg.PlotWidget):
    def __init__(self, title):
        super().__init__()
        self.title_text = title
        self.theme = "dark"
        self.setMinimumHeight(190)
        self.setMouseEnabled(False, False)
        self.setMenuEnabled(False)
        self.hideButtons()

    def _reset(self, empty):
        p = palette(self.theme)
        self.clear()
        self.setBackground(p["panel"])
        self.setTitle(self.title_text + (" (no data)" if empty else ""), color=p["text"], size="10pt")
        for side in ("left", "bottom"):
            axis = self.getAxis(side)
            axis.setPen(p["border"])
            axis.setTextPen(p["muted"])
            axis.setTicks(None)
        return p

    def bars(self, labels, values, colors=None):
        p = self._reset(not any(values))
        if not values:
            return
        x = list(range(len(values)))
        self.addItem(pg.BarGraphItem(x=x, height=values, width=0.65,
                                     brushes=colors or [p["accent"]] * len(values), pen=None))
        step = max(1, len(labels) // 8)
        self.getAxis("bottom").setTicks([[(i, str(labels[i])[:12]) for i in x[::step]]])
        self.setXRange(-0.6, len(values) - 0.4, padding=0)
        self.setYRange(0, max(max(values), 1) * 1.15, padding=0)

    def lines(self, series, x_range=(0, 1), y_range=(0, 1.02)):
        self._reset(not series)
        if self.plotItem.legend:
            self.plotItem.legend.clear()
        elif series:
            self.addLegend(offset=(-10, -10), labelTextSize="8pt")
        for i, (name, x, y) in enumerate(series):
            self.plot(x, y, pen=pg.mkPen(pg.intColor(i, max(len(series), 6)), width=2), name=name)
        self.setXRange(*x_range, padding=0)
        self.setYRange(*y_range, padding=0)
