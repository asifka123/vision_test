import re
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_image(path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def discover_images(folder, recursive: bool = True) -> list[str]:
    it = Path(folder).rglob("*") if recursive else Path(folder).glob("*")
    return sorted(str(p) for p in it if p.is_file() and is_image(p))


def unique_path(path) -> Path:
    """Return a path that does not exist yet, so nothing is ever overwritten."""
    path = Path(path)
    candidate, i = path, 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        i += 1
    return candidate


def safe_name(text: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", text).strip(" .") or "item"
