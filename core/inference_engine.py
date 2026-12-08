import threading
from pathlib import Path

from .base_model import BaseModel, ModelError
from .onnx_adapter import ONNXModelAdapter
from .ultralytics_adapter import UltralyticsModelAdapter


def create_adapter(path, task="auto", device="auto", decoder="auto", class_names=None) -> BaseModel:
    suffix = Path(path).suffix.lower()
    if suffix == ".pt":
        return UltralyticsModelAdapter(path, task, device)
    if suffix == ".onnx":
        return ONNXModelAdapter(path, task, device, decoder, class_names)
    raise ModelError(f"Unsupported model format '{suffix}'. Supported: .pt and .onnx")


class InferenceEngine:
    """Holds at most one loaded model and serialises all access to it."""

    def __init__(self):
        self._lock = threading.RLock()
        self.model: BaseModel | None = None

    def load(self, path, **options) -> BaseModel:
        adapter = create_adapter(path, **options)
        with self._lock:
            adapter.load_model()          # a failed load keeps the previous model
            if self.model is not None:
                self.model.unload_model()
            self.model = adapter
        return adapter

    def unload(self):
        with self._lock:
            if self.model is not None:
                self.model.unload_model()
                self.model = None

    def predict(self, image, conf=None, iou=None):
        with self._lock:
            if self.model is None:
                raise ModelError("No model is loaded. Load a model first.")
            if conf is not None:
                self.model.set_confidence_threshold(conf)
            if iou is not None:
                self.model.set_iou_threshold(iou)
            return self.model.predict(image)
