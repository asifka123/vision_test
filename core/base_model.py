from abc import ABC, abstractmethod

import numpy as np

from .prediction import InferenceResult, ModelInfo

TASKS = ("detect", "segment")


class ModelError(Exception):
    """An error with a message meant to be shown to the user."""


class BaseModel(ABC):
    def __init__(self, path: str, task: str = "auto", device: str = "auto"):
        self.path = str(path)
        self.requested_task = task
        self.requested_device = device
        self.device = "cpu"
        self.task = None
        self.conf = 0.25
        self.iou = 0.45
        self.max_det = 300

    @abstractmethod
    def load_model(self) -> None: ...

    @abstractmethod
    def unload_model(self) -> None: ...

    @abstractmethod
    def predict(self, image: np.ndarray) -> InferenceResult:
        """image is a BGR uint8 array; coordinates returned in original pixels."""

    @abstractmethod
    def get_class_names(self) -> dict: ...

    @abstractmethod
    def get_model_info(self) -> ModelInfo: ...

    def set_confidence_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1")
        self.conf = float(value)

    def set_iou_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("IoU threshold must be between 0 and 1")
        self.iou = float(value)

    def warmup(self, runs: int = 2) -> None:
        dummy = np.zeros((640, 640, 3), np.uint8)
        for _ in range(runs):
            self.predict(dummy)


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False
