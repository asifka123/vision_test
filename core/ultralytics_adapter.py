import gc
import os
from pathlib import Path

import numpy as np

from .base_model import TASKS, BaseModel, ModelError, cuda_available
from .prediction import InferenceResult, Mask, ModelInfo, Prediction


class UltralyticsModelAdapter(BaseModel):
    def __init__(self, path, task="auto", device="auto"):
        super().__init__(path, task, device)
        self._model = None
        self._imgsz = None

    def load_model(self):
        if not Path(self.path).is_file():
            raise ModelError(f"Model file not found: {self.path}")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise ModelError("Ultralytics/PyTorch could not be imported. Run "
                             f"'pip install -r requirements.txt'.\n\n{exc}") from exc
        if self.requested_device == "cuda" and not cuda_available():
            raise ModelError("CUDA was requested but PyTorch cannot see a CUDA device. "
                             "Select CPU or Auto, or install a CUDA build of PyTorch.")
        self.device = "cuda" if self.requested_device != "cpu" and cuda_available() else "cpu"
        try:
            model = YOLO(self.path)
            detected = model.task
            names = model.names
        except ModuleNotFoundError as exc:
            raise ModelError(f"Missing dependency or unsupported architecture: {exc}") from exc
        except Exception as exc:
            raise ModelError(f"Invalid or unsupported .pt model: {exc}") from exc
        if detected not in TASKS:
            raise ModelError(f"This model's task is '{detected}'. Only object detection and "
                             "instance segmentation are supported.")
        if self.requested_task in TASKS and self.requested_task != detected:
            raise ModelError(f"The model metadata says '{detected}', but "
                             f"'{self.requested_task}' was selected. Use Auto.")
        self._model, self.task = model, detected
        self._names = {int(k): str(v) for k, v in dict(names).items()}
        args = getattr(model.model, "args", {}) or {}
        self._imgsz = args.get("imgsz", 640) if isinstance(args, dict) else 640
        try:
            self.warmup()
        except Exception as exc:
            self.unload_model()
            raise ModelError(f"Model failed to initialise on {self.device}: {exc}") from exc

    def unload_model(self):
        self._model = None
        gc.collect()
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()

    def predict(self, image: np.ndarray) -> InferenceResult:
        if self._model is None:
            raise ModelError("No model is loaded")
        r = self._model.predict(image, conf=self.conf, iou=self.iou, imgsz=self._imgsz,
                                device=0 if self.device == "cuda" else "cpu",
                                max_det=self.max_det, retina_masks=True,
                                save=False, verbose=False)[0]
        # Ultralytics' profiler synchronises CUDA before reading the clock.
        speed = r.speed
        preds = []
        boxes = r.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            masks = None
            if self.task == "segment" and r.masks is not None:
                masks = r.masks.data.cpu().numpy() > 0.5
            for i, (box, c, k) in enumerate(zip(xyxy, confs, classes)):
                preds.append(Prediction(
                    int(k), self._names.get(int(k), str(k)), float(c),
                    tuple(float(v) for v in box),
                    Mask.from_full(masks[i]) if masks is not None else None,
                    float(speed["inference"])))
        return InferenceResult(preds, float(speed["preprocess"]),
                               float(speed["inference"]), float(speed["postprocess"]))

    def get_class_names(self):
        return dict(self._names)

    def get_model_info(self):
        return ModelInfo(self.path, "pt", self.task, self.get_class_names(),
                         f"imgsz={self._imgsz}, BGR input handled by Ultralytics", self.device)
