import json
from pathlib import Path

import yaml

from core.base_model import ModelError
from core.onnx_adapter import parse_names


def load_class_file(path) -> dict:
    """A .txt with one name per line, or a YAML file with a 'names' entry."""
    text = Path(path).read_text("utf-8-sig")
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        return parse_names(yaml.safe_load(text)["names"])
    return parse_names([line.strip() for line in text.splitlines() if line.strip()])


class ModelManager:
    """Registry of validated models; the engine keeps only the active one in memory."""

    def __init__(self, engine, repo):
        self.engine = engine
        self.repo = repo
        self.active_id = None

    def register(self, name, path, options) -> int:
        """Load (which validates) and then add to the registry."""
        path = str(Path(path).resolve())
        model = self.engine.load(path, **self._kwargs(options))
        self.active_id = self.repo.add_model(name or Path(path).stem, model.get_model_info(), options)
        return self.active_id

    def load(self, model_id, device=None):
        row = self.repo.model(model_id)
        if not row:
            raise ModelError("That model is no longer registered")
        options = json.loads(row["options"])
        if device:
            options["device"] = device
        self.engine.load(row["model_path"], **self._kwargs(options))
        self.active_id = model_id
        self.repo.touch_model(model_id)

    def unload(self):
        self.engine.unload()
        self.active_id = None

    def remove(self, model_id):
        if model_id == self.active_id:
            self.unload()
        self.repo.remove_model(model_id)

    @staticmethod
    def _kwargs(options):
        kw = {k: options[k] for k in ("task", "device", "decoder") if options.get(k)}
        if options.get("class_names"):
            kw["class_names"] = parse_names(options["class_names"])
        return kw
