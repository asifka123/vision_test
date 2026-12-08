from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Mask:
    """Boolean mask stored only for its own region, to save memory."""
    data: np.ndarray          # bool, shape (h, w)
    x: int
    y: int
    full_shape: tuple         # (H, W) of the source image

    @classmethod
    def from_full(cls, full: np.ndarray) -> "Mask":
        full = full.astype(bool)
        ys, xs = np.nonzero(full)
        if xs.size == 0:
            return cls(np.zeros((1, 1), bool), 0, 0, full.shape)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        return cls(full[y0:y1, x0:x1].copy(), int(x0), int(y0), full.shape)

    def to_full(self) -> np.ndarray:
        out = np.zeros(self.full_shape, bool)
        h, w = self.data.shape
        out[self.y:self.y + h, self.x:self.x + w] = self.data
        return out

    @property
    def area(self) -> int:
        return int(self.data.sum())

    def iou(self, other: "Mask") -> float:
        x0, y0 = max(self.x, other.x), max(self.y, other.y)
        x1 = min(self.x + self.data.shape[1], other.x + other.data.shape[1])
        y1 = min(self.y + self.data.shape[0], other.y + other.data.shape[0])
        inter = 0
        if x1 > x0 and y1 > y0:
            a = self.data[y0 - self.y:y1 - self.y, x0 - self.x:x1 - self.x]
            b = other.data[y0 - other.y:y1 - other.y, x0 - other.x:x1 - other.x]
            inter = int((a & b).sum())
        union = self.area + other.area - inter
        return inter / union if union else 0.0


@dataclass
class Prediction:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple
    segmentation_mask: Optional[Mask] = None
    inference_time_ms: float = 0.0


@dataclass
class InferenceResult:
    predictions: list = field(default_factory=list)
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms


@dataclass
class ModelInfo:
    path: str
    format: str                       # "pt" or "onnx"
    task: str                         # "detect" or "segment"
    class_names: dict
    input_info: str = ""
    device: str = "cpu"
    details: str = ""
