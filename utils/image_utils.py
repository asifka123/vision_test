"""Image I/O that also works with non-ASCII Windows paths."""
from pathlib import Path

import cv2
import numpy as np


class ImageError(Exception):
    pass


def read_image(path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise ImageError(f"Image file not found: {path}")
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error) as exc:
        raise ImageError(f"Cannot read {path.name}: {exc}") from exc
    if image is None:
        raise ImageError(f"Invalid or unsupported image file: {path.name}")
    return image


def write_image(path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ImageError(f"Could not encode image as {path.suffix}")
    buf.tofile(str(path))
