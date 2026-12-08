from PyQt6.QtWidgets import QFormLayout, QGroupBox

from .common import fmt, label

FIELDS = ["Current FPS", "Average FPS", "Inference (ms)", "Preprocess (ms)", "Postprocess (ms)",
          "Total (ms)", "Objects", "Camera resolution", "Model", "Device"]


class PerformancePanel(QGroupBox):
    def __init__(self):
        super().__init__("Performance (rolling 30 frames)")
        form = QFormLayout(self)
        self.values = {}
        for f in FIELDS:
            self.values[f] = label("—", wrap=True)
            form.addRow(f, self.values[f])

    def set(self, key, value):
        self.values[key].setText(str(value))

    def update_metrics(self, m, objects):
        for key, field, pattern in (("fps", "Current FPS", "{:.1f}"), ("avg_fps", "Average FPS", "{:.1f}"),
                                    ("inference_ms", "Inference (ms)", "{:.1f}"),
                                    ("preprocess_ms", "Preprocess (ms)", "{:.1f}"),
                                    ("postprocess_ms", "Postprocess (ms)", "{:.1f}"),
                                    ("total_ms", "Total (ms)", "{:.1f}")):
            self.set(field, fmt(m[key] or None, pattern))
        self.set("Objects", objects)
