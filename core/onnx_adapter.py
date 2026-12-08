"""ONNX Runtime adapter for Ultralytics-style YOLO detection/segmentation exports.

Two output layouts are decoded, and the layout must match the tensor shapes exactly:
  raw : [1, 4+nc(+nm), anchors]  cx,cy,w,h + class scores (+ mask coefficients); needs NMS
  nms : [1, N, 6(+nm)]           x1,y1,x2,y2,score,class (+ mask coefficients)
Segmentation adds a prototype output [1, nm, mh, mw]. Anything else is rejected.
"""
import ast
import time
from pathlib import Path

import cv2
import numpy as np

from .base_model import TASKS, BaseModel, ModelError
from .prediction import InferenceResult, Mask, ModelInfo, Prediction

DECODERS = ("auto", "raw", "nms")


def letterbox(image, size):
    h, w = image.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (tw - nw) / 2, (th - nh) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    out = cv2.copyMakeBorder(image, top, th - nh - top, left, tw - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top), (nw, nh)


def nms(boxes, scores, iou_thr):
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = (rb - lt).clip(0).prod(axis=1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, int)


def parse_names(value):
    """Accepts a metadata string, a dict or a list."""
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if isinstance(value, (list, tuple)):
        value = dict(enumerate(value))
    return {int(k): str(v) for k, v in value.items()}


class ONNXModelAdapter(BaseModel):
    def __init__(self, path, task="auto", device="auto", decoder="auto", class_names=None):
        super().__init__(path, task, device)
        if decoder not in DECODERS:
            raise ModelError(f"Unknown ONNX decoder '{decoder}'")
        self.decoder = decoder
        self._user_names = class_names
        self._session = None

    def load_model(self):
        if not Path(self.path).is_file():
            raise ModelError(f"Model file not found: {self.path}")
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise ModelError(f"ONNX Runtime is not available: {exc}") from exc
        providers = ort.get_available_providers()
        has_cuda = "CUDAExecutionProvider" in providers
        if self.requested_device == "cuda" and not has_cuda:
            raise ModelError("CUDAExecutionProvider is not available. Install onnxruntime-gpu "
                             f"or choose CPU/Auto. Available providers: {', '.join(providers)}")
        wanted = ["CPUExecutionProvider"]
        if has_cuda and self.requested_device != "cpu":
            if hasattr(ort, "preload_dlls"):
                try:
                    import torch  # noqa: F401  (makes bundled CUDA DLLs loadable)
                    ort.preload_dlls()
                except Exception:
                    pass
            wanted.insert(0, "CUDAExecutionProvider")
        try:
            session = ort.InferenceSession(self.path, providers=wanted)
        except Exception as exc:
            raise ModelError(f"Invalid or incompatible ONNX model: {exc}") from exc
        active = session.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
        if self.requested_device == "cuda" and self.device != "cuda":
            raise ModelError("ONNX Runtime could not initialise the CUDA provider (check the "
                             "CUDA/cuDNN versions). Choose CPU or Auto.")

        meta = session.get_modelmeta().custom_metadata_map or {}
        inputs = session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ModelError("Expected a single NCHW image input; found "
                             f"{[(i.name, i.shape) for i in inputs]}")
        inp = inputs[0]
        if inp.type not in ("tensor(float)", "tensor(float16)"):
            raise ModelError(f"Unsupported ONNX input type {inp.type}")
        self._dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        n, c, h, w = inp.shape
        if isinstance(c, int) and c != 3:
            raise ModelError(f"Expected a 3-channel NCHW input, got shape {inp.shape}")
        if isinstance(n, int) and n != 1:
            raise ModelError(f"Only batch size 1 is supported (model batch is {n}). Re-export.")
        imgsz = None
        if "imgsz" in meta:
            imgsz = ast.literal_eval(meta["imgsz"])
            imgsz = [imgsz, imgsz] if isinstance(imgsz, int) else list(imgsz)
        h = h if isinstance(h, int) else (imgsz[0] if imgsz else 640)
        w = w if isinstance(w, int) else (imgsz[1] if imgsz else 640)
        self._size, self._input_name = (h, w), inp.name

        names = self._user_names or meta.get("names")
        if not names:
            raise ModelError("This ONNX file has no class-name metadata. Provide a class names "
                             "file and choose the task and decoder explicitly.")
        try:
            self._names = parse_names(names)
        except Exception as exc:
            raise ModelError(f"Could not read class names: {exc}") from exc

        detected = meta.get("task")
        if detected and detected not in TASKS:
            raise ModelError(f"Unsupported task '{detected}' (only detect and segment).")
        if detected and self.requested_task in TASKS and self.requested_task != detected:
            raise ModelError(f"Model metadata says '{detected}', not '{self.requested_task}'.")
        task = detected or (self.requested_task if self.requested_task in TASKS else None)
        if not task:
            raise ModelError("The task cannot be determined from this model. Select Detection "
                             "or Segmentation manually.")

        try:
            dummy = np.zeros((1, 3, h, w), self._dtype)
            outputs = session.run(None, {self._input_name: dummy})
        except Exception as exc:
            raise ModelError(f"Test run failed (input {inp.shape}): {exc}") from exc
        shapes = [list(o.shape) for o in outputs]

        decoder = self.decoder
        if decoder == "auto":
            if not meta.get("names") or "ultralytics" not in meta.get("author", "").lower():
                raise ModelError("Not an Ultralytics export, so the output format is unknown "
                                 f"(outputs {shapes}). Select the decoder manually only if you "
                                 "know the layout.")
            args = ast.literal_eval(meta["args"]) if meta.get("args") else {}
            end2end = str(meta.get("end2end", "")).lower() == "true"
            decoder = "nms" if (end2end or args.get("nms")) else "raw"

        nc = len(self._names)
        nm = 0
        if task == "segment":
            if len(shapes) != 2 or len(shapes[1]) != 4:
                raise ModelError(f"Segmentation needs a detection and a prototype output; got {shapes}")
            nm = shapes[1][1]
        elif len(shapes) != 1:
            raise ModelError(f"Detection expects one output; got {shapes}. Wrong task?")
        out = shapes[0]
        ok = len(out) == 3 and out[0] == 1 and (
            out[1] == 4 + nc + nm if decoder == "raw" else out[2] == 6 + nm)
        if not ok:
            expected = f"[1, {4 + nc + nm}, anchors]" if decoder == "raw" else f"[1, N, {6 + nm}]"
            raise ModelError(f"Output shape {out} does not match the '{decoder}' layout "
                             f"{expected} for {nc} classes. This export is not supported.")
        self._session, self.task, self._decoder = session, task, decoder
        self._nm, self._shapes = nm, shapes
        self._input_desc = f"{inp.name} {inp.shape} {inp.type}"
        self.warmup()

    def unload_model(self):
        self._session = None

    def predict(self, image):
        if self._session is None:
            raise ModelError("No model is loaded")
        t0 = time.perf_counter()
        boxed, ratio, pad, new_size = letterbox(image, self._size)
        blob = boxed[:, :, ::-1].transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=self._dtype) / self._dtype(255)
        t1 = time.perf_counter()
        # session.run returns host arrays, so GPU work has finished when it returns.
        outputs = self._session.run(None, {self._input_name: blob})
        t2 = time.perf_counter()
        preds = self._decode(outputs, image.shape[:2], ratio, pad, new_size)
        t3 = time.perf_counter()
        inf = (t2 - t1) * 1000
        for p in preds:
            p.inference_time_ms = inf
        return InferenceResult(preds, (t1 - t0) * 1000, inf, (t3 - t2) * 1000)

    def _decode(self, outputs, shape, ratio, pad, new_size):
        out = outputs[0][0].astype(np.float32)
        nc = len(self._names)
        if self._decoder == "raw":
            out = out.T
            scores = out[:, 4:4 + nc]
            classes = scores.argmax(1)
            conf = scores[np.arange(len(out)), classes]
            keep = conf > self.conf
            out, classes, conf = out[keep], classes[keep], conf[keep]
            cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
            boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            coeffs = out[:, 4 + nc:]
            if len(out):
                top = np.argsort(-conf, kind="stable")[:30000]
                boxes, conf, classes, coeffs = boxes[top], conf[top], classes[top], coeffs[top]
                offset = classes[:, None] * (max(self._size) * 4.0)  # class-aware NMS
                k = nms(boxes + offset, conf, self.iou)[:self.max_det]
                boxes, conf, classes, coeffs = boxes[k], conf[k], classes[k], coeffs[k]
        else:
            keep = out[:, 4] > self.conf
            out = out[keep][:self.max_det]
            boxes, conf, classes = out[:, :4].copy(), out[:, 4], out[:, 5].astype(int)
            coeffs = out[:, 6:]
        if not len(boxes):
            return []

        h, w = shape
        orig = (boxes - np.array([pad[0], pad[1]] * 2)) / ratio
        orig[:, [0, 2]] = orig[:, [0, 2]].clip(0, w)
        orig[:, [1, 3]] = orig[:, [1, 3]].clip(0, h)
        protos = outputs[1][0].astype(np.float32) if self.task == "segment" else None

        preds = []
        for i in range(len(boxes)):
            x0, y0, x1, y1 = orig[i]
            if x1 <= x0 or y1 <= y0:
                continue
            mask = None
            if protos is not None:
                mask = self._mask(coeffs[i], protos, orig[i], shape, pad, new_size)
            k = int(classes[i])
            preds.append(Prediction(k, self._names.get(k, str(k)), float(conf[i]),
                                    tuple(float(v) for v in orig[i]), mask))
        return preds

    def _mask(self, coeff, protos, box, shape, pad, new_size):
        nm, mh, mw = protos.shape
        logits = (coeff @ protos.reshape(nm, -1)).reshape(mh, mw)
        # Remove letterbox padding in prototype space, then resize to the original image.
        sx, sy = mw / self._size[1], mh / self._size[0]
        left, top = int(round(pad[0] * sx)), int(round(pad[1] * sy))
        right = int(round((pad[0] + new_size[0]) * sx))
        bottom = int(round((pad[1] + new_size[1]) * sy))
        full = cv2.resize(logits[top:bottom, left:right], (shape[1], shape[0]),
                          interpolation=cv2.INTER_LINEAR)
        x0, y0 = int(np.floor(box[0])), int(np.floor(box[1]))
        x1, y1 = int(np.ceil(box[2])), int(np.ceil(box[3]))
        crop = full[y0:y1, x0:x1] > 0.0  # logit 0 == probability 0.5
        return Mask(crop.copy(), x0, y0, shape)

    def get_class_names(self):
        return dict(self._names)

    def get_model_info(self):
        return ModelInfo(self.path, "onnx", self.task, self.get_class_names(),
                         f"{self._input_desc}; run at {self._size[0]}x{self._size[1]}, RGB /255, letterbox",
                         self.device, f"decoder={self._decoder}, outputs={self._shapes}"
                         + ("; NMS is built into this export, so its internal thresholds also apply"
                            if self._decoder == "nms" else ""))
