# Vision TestBench

Desktop app (PyQt6) to test, evaluate and monitor trained YOLO detection and segmentation
models (`.pt` and `.onnx`) without retraining.

## Run on Windows

Install Python 3.11+ (64-bit), then double-click `run_windows.bat`, or:

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python main.py

The first install downloads PyTorch and takes a while.

If an installation fails part-way, delete the `.venv` folder and run again.

### NVIDIA GPU (optional)

The app runs on CPU without any extra step. For CUDA:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
    pip uninstall -y onnxruntime
    pip install onnxruntime-gpu

Choose the CUDA index that matches your driver at https://pytorch.org/get-started/locally/ and
check the CUDA version required by your `onnxruntime-gpu` release. Never install `onnxruntime`
and `onnxruntime-gpu` together.

## Workflow

1. **Load model** (toolbar): pick a file, validate, add.
2. **Image Testing**: add images or a folder, Run, inspect, review, export.
3. **Live Testing**: Scan, pick a camera (or type a video path / stream URL), Start testing.
4. **Model Evaluation**: filter and review stored predictions, or evaluate against YOLO labels.
5. **Test History**: reopen, export or delete sessions.

Only load `.pt` files you trust: PyTorch checkpoints can execute code.

## Supported ONNX layouts

| Decoder | Detection output | Notes |
|---|---|---|
| raw | `[1, 4+classes(+mask coeffs), anchors]` | app applies class-aware NMS |
| nms | `[1, N, 6(+mask coeffs)]` | NMS / NMS-free export; built-in thresholds also apply |

Segmentation also needs a prototype output `[1, M, H, W]`. Batch size must be 1.
`Auto` works for Ultralytics exports (it reads their metadata). For other files, choose the task
and decoder yourself and provide a class names file; only do this if you know the layout
(input is assumed RGB, 0-1, letterboxed). Other layouts (for example YOLOv5 `5+classes`) are rejected.

`.pt` and `.onnx` results can differ slightly: `.pt` inference uses a minimal rectangle,
a fixed-size ONNX export pads to a square.

## Evaluation method

Dataset: an images folder with YOLO `.txt` labels (found through `images/` -> `labels/`, next to
the image, or a folder you choose). Without a `data.yaml`, label class ids must equal model class ids;
with one, classes are mapped by name.

* One-to-one greedy matching by descending confidence, per class.
* AP: 101-point interpolation; mAP@50:95 averages IoU 0.50 to 0.95.
* Precision, recall, F1, TP, FP, FN and the confusion matrix use the chosen confidence and IoU.
* Segmentation reports box and mask metrics; it requires polygon labels.
* No COCO "crowd" or area-range handling. Values can differ a little from `yolo val`, which uses
  different preprocessing, NMS and AP integration.

Manual review labels are your own judgement and are never mixed into these metrics.

## Data

Everything is stored in `VisionTestBench_Data/` (configurable in Settings, applied after restart):
`database/history.db`, `sessions/`, `exports/`, `logs/`, `models/`. Tested images are referenced
where they are, not copied. Captured camera frames are saved inside the session. Keep original
images in place to re-open them later. Settings live in `config.yaml`.

## Tests

    pytest

## Layout

`core/` inference, evaluation (no GUI code) · `database/` SQLite and migrations ·
`reporting/` CSV, Excel, images · `app/` PyQt6 pages, widgets, workers · `utils/` helpers.
