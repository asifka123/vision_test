from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from app.widgets.charts import Chart
from app.widgets.common import button, fmt, label
from app.widgets.metric_cards import MetricGrid


class DashboardPage(QWidget):
    def __init__(self, ctx, actions):
        """actions: dict of name -> callable for the quick-action buttons."""
        super().__init__()
        self.ctx = ctx
        v = QVBoxLayout(self)
        v.addWidget(label("Overview", "title"))
        bar = QHBoxLayout()
        for i, (text, fn) in enumerate(actions.items()):
            bar.addWidget(button(text, fn, primary=i == 0))
        bar.addStretch()
        v.addLayout(bar)
        self.cards = MetricGrid(["Models", "Images tested", "Test sessions", "Live sessions", "Avg inference"])
        v.addWidget(self.cards)
        self.latest = label("", wrap=True)
        self.recent = label("", wrap=True)
        v.addWidget(self.latest)
        v.addWidget(self.recent)
        self.empty = label("No test history yet. Load a model, then run an image or live test.", "muted")
        v.addWidget(self.empty)
        self.charts = QWidget()
        g = QGridLayout(self.charts)
        g.setContentsMargins(0, 0, 0, 0)
        self.by_day, self.by_class = Chart("Testing sessions per day"), Chart("Predictions by class")
        self.review = Chart("Manually reviewed images")
        self.times = Chart("Average inference time per session (ms)")
        for i, c in enumerate((self.by_day, self.by_class, self.review, self.times)):
            g.addWidget(c, i // 2, i % 2)
        v.addWidget(self.charts, 1)
        v.addStretch()

    def refresh(self):
        repo = self.ctx.repo
        s = repo.stats()
        for title, value in (("Models", s["models"]), ("Images tested", s["images"]),
                             ("Test sessions", s["sessions"]), ("Live sessions", s["live"]),
                             ("Avg inference", fmt(s["avg_ms"], "{:.1f} ms"))):
            self.cards.set(title, value)
        sessions = repo.sessions()
        self.empty.setVisible(not sessions)
        self.charts.setVisible(bool(sessions))
        self.latest.setText("" if not sessions else
                            "Latest session: #{session_id} · {session_type} · {model_name} · {start_time} · "
                            "{image_count} image(s) · {status}".format(**sessions[0]))
        models = repo.models()[:5]
        self.recent.setText("Recently used models: " + (", ".join(m["model_name"] for m in models) or "none"))
        for c in (self.by_day, self.by_class, self.review, self.times):
            c.theme = self.ctx.settings["theme"]
        self.by_day.bars([d["day"][5:] for d in s["by_day"]], [d["n"] for d in s["by_day"]])
        self.by_class.bars([d["class_name"] for d in s["by_class"]], [d["n"] for d in s["by_class"]])
        counts = repo.review_counts()
        names = ["Correct", "Incorrect", "Needs Review"]
        values = [counts[n] for n in names]
        self.review.bars(names if any(values) else [], values if any(values) else [],
                         ["#35c47c", "#ef5b5b", "#e8b339"])
        self.times.bars([f"#{d['session_id']}" for d in s["session_times"]], [d["t"] for d in s["session_times"]])
