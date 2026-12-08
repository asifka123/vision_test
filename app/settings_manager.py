import logging
from pathlib import Path

import yaml

log = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "theme": "dark",
    "model_dir": "",
    "export_dir": "",
    "data_dir": "",
    "confidence": 0.25,
    "iou": 0.45,
    "device": "auto",
    "camera_width": 640,
    "camera_height": 480,
    "display_fps": 30,
    "save_prediction_images": True,
}


class Settings:
    def __init__(self, path=None):
        self.path = Path(path or APP_DIR / "config.yaml")
        self.values = dict(DEFAULTS)
        if self.path.is_file():
            try:
                loaded = yaml.safe_load(self.path.read_text("utf-8")) or {}
                for key, default in DEFAULTS.items():
                    value = loaded.get(key, default)
                    same = isinstance(value, type(default)) or \
                        (isinstance(default, float) and isinstance(value, int))
                    self.values[key] = value if same else default
            except Exception as exc:
                log.warning("Ignoring unreadable settings file %s: %s", self.path, exc)

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value):
        if key not in DEFAULTS:
            raise KeyError(key)
        self.values[key] = value

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(yaml.safe_dump(self.values, sort_keys=False, allow_unicode=True), "utf-8")

    @property
    def data_dir(self) -> Path:
        return Path(self["data_dir"]) if self["data_dir"] else APP_DIR / "VisionTestBench_Data"

    @property
    def export_dir(self) -> Path:
        return Path(self["export_dir"]) if self["export_dir"] else self.data_dir / "exports"

    @property
    def model_dir(self) -> Path:
        return Path(self["model_dir"]) if self["model_dir"] else self.data_dir / "models"
