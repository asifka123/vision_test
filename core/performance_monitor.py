import time
from collections import deque


class PerformanceMonitor:
    """Rolling-window live metrics plus whole-run averages. Warm-up is never recorded."""

    def __init__(self, window: int = 30):
        self._stamps = deque(maxlen=window)
        self._samples = deque(maxlen=window)
        self.reset()

    def reset(self):
        self._stamps.clear()
        self._samples.clear()
        self.frames = 0
        self._active = 0.0
        self._intervals = 0
        self._sum_inf = 0.0

    def break_timeline(self):
        """Call after a pause so the gap does not count against FPS."""
        self._stamps.clear()

    def add(self, pre, inf, post, now=None):
        now = time.perf_counter() if now is None else now
        if self._stamps:
            self._active += now - self._stamps[-1]
            self._intervals += 1
        self._stamps.append(now)
        self._samples.append((pre, inf, post))
        self.frames += 1
        self._sum_inf += inf

    def snapshot(self) -> dict:
        n = len(self._samples)
        pre, inf, post = (sum(s[i] for s in self._samples) / n if n else 0.0 for i in range(3))
        span = self._stamps[-1] - self._stamps[0] if len(self._stamps) > 1 else 0.0
        return {
            "fps": (len(self._stamps) - 1) / span if span > 0 else 0.0,
            "avg_fps": self._intervals / self._active if self._active > 0 else 0.0,
            "preprocess_ms": pre, "inference_ms": inf, "postprocess_ms": post,
            "total_ms": pre + inf + post,
            "avg_inference_ms": self._sum_inf / self.frames if self.frames else None,
            "frames": self.frames,
        }
