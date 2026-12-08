"""YOLO label files: 'cls cx cy w h' (detection) or 'cls x1 y1 x2 y2 ...' (polygon), normalised."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from core.onnx_adapter import parse_names
from core.prediction import Mask
from utils.file_utils import discover_images


class LabelError(Exception):
    pass


@dataclass
class GroundTruth:
    class_id: int
    bbox_xyxy: tuple
    polygon: Optional[np.ndarray] = None  # pixel coordinates, (n, 2)

    def mask(self, shape) -> Mask:
        canvas = np.zeros(shape, np.uint8)
        cv2.fillPoly(canvas, [np.round(self.polygon).astype(np.int32)], 1)
        return Mask.from_full(canvas)


def find_label(image_path, images_root, labels_root=None) -> Optional[Path]:
    image_path = Path(image_path)
    if labels_root:
        rel = image_path.relative_to(images_root).with_suffix(".txt")
        candidates = [Path(labels_root) / rel]
    else:
        parts = list(image_path.parts)
        candidates = []
        for i in range(len(parts) - 2, -1, -1):  # standard .../images/... -> .../labels/...
            if parts[i].lower() == "images":
                candidates.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
                break
        candidates.append(image_path.with_suffix(".txt"))
        candidates.append(image_path.parent.parent / "labels" / f"{image_path.stem}.txt")
    return next((c for c in candidates if c.is_file()), None)


def parse_label_file(path, width, height) -> list:
    out = []
    for number, line in enumerate(Path(path).read_text("utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(v) for v in parts]
            cls = int(values[0])
            if cls != values[0] or cls < 0:
                raise ValueError("class id must be a non-negative integer")
            coords = np.array(values[1:])
            if not np.all(np.isfinite(coords)) or coords.min(initial=0) < -0.01 or coords.max(initial=0) > 1.01:
                raise ValueError("coordinates must be normalised to 0..1")
            if len(coords) == 4:
                cx, cy, w, h = coords
                if w <= 0 or h <= 0:
                    raise ValueError("box width and height must be positive")
                box = ((cx - w / 2) * width, (cy - h / 2) * height,
                       (cx + w / 2) * width, (cy + h / 2) * height)
                out.append(GroundTruth(cls, box))
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                poly = coords.reshape(-1, 2) * [width, height]
                box = (*poly.min(0), *poly.max(0))
                out.append(GroundTruth(cls, tuple(float(v) for v in box), poly))
            else:
                raise ValueError("expected 4 box values or at least 3 polygon points")
        except ValueError as exc:
            raise LabelError(f"{Path(path).name} line {number}: {exc}") from exc
    return out


def load_dataset_names(yaml_path) -> dict:
    data = yaml.safe_load(Path(yaml_path).read_text("utf-8"))
    if not isinstance(data, dict) or "names" not in data:
        raise LabelError("The dataset YAML has no 'names' entry")
    return parse_names(data["names"])


def class_id_map(dataset_names: dict, model_names: dict) -> dict:
    """Map dataset class ids to model class ids by name."""
    by_name = {v.strip().lower(): k for k, v in model_names.items()}
    missing = [n for n in dataset_names.values() if n.strip().lower() not in by_name]
    if missing:
        raise LabelError(f"Dataset classes not known to the model: {', '.join(missing)}")
    return {k: by_name[v.strip().lower()] for k, v in dataset_names.items()}


def scan_dataset(images_root, labels_root=None, missing_as_empty=False):
    """Returns ([(image_path, label_path or None)], number of images skipped for lack of labels)."""
    pairs, skipped, found = [], 0, 0
    for image in discover_images(images_root):
        label = find_label(image, images_root, labels_root)
        found += label is not None
        if label is None and not missing_as_empty:
            skipped += 1
            continue
        pairs.append((image, label))
    if not found:
        raise LabelError("No label files were found for these images. Check the labels folder.")
    return pairs, skipped
