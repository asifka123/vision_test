import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from utils.file_utils import unique_path
from .csv_exporter import detail_rows

HEAD_FILL = PatternFill("solid", fgColor="1F3A5F")


def _sheet(wb, title, header, rows):
    ws = wb.create_sheet(title)
    ws.append(header)
    for row in rows:
        ws.append([ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v for v in row])
        for cell in ws[ws.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"  # never interpret text as a formula
            elif isinstance(cell.value, float):
                cell.number_format = "0.0000"
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    if ws.max_row > 1:
        ws.auto_filter.ref = ws.dimensions
    for i, column in enumerate(ws.columns, 1):
        width = max(len(str(c.value)) if c.value is not None else 0 for c in column)
        ws.column_dimensions[get_column_letter(i)].width = min(max(width + 2, 11), 70)
    return ws


def export_excel(repo, session_id, path) -> Path:
    s = repo.session(session_id)
    if not s:
        raise ValueError(f"Session {session_id} no longer exists")
    results = repo.results(session_id)
    details = detail_rows(repo, session_id)
    review = repo.review_counts(session_id)
    model = repo.model(s["model_id"]) if s["model_id"] else None
    wb = Workbook()
    wb.remove(wb.active)

    summary = [("Session ID", session_id), ("Session type", s["session_type"]),
               ("Status", s["status"]), ("Started", s["start_time"]), ("Ended", s["end_time"]),
               ("Model name", s["model_name"]), ("Model path", s["model_path"]),
               ("Model format", s["model_format"]), ("Task", s["model_task"]),
               ("Classes", ", ".join(json.loads(model["class_names"]).values()) if model else None),
               ("Dataset / folder", s["dataset_path"]), ("Device", s["device"]),
               ("Confidence threshold", s["confidence"]), ("NMS IoU threshold", s["iou"]),
               ("Images stored", s["image_count"]), ("Predictions", s["prediction_count"]),
               ("Frames processed (live)", s["frames_processed"])]
    _sheet(wb, "Session Summary", ["Field", "Value"], summary)

    _sheet(wb, "Image Results",
           ["Image filename", "Image path", "Detections", "Inference (ms)", "Review status", "Error"],
           [(Path(r["image_path"]).name, r["image_path"], r["prediction_count"], r["inference_time"],
             r["review_status"], r["error"]) for r in results])

    keys = ["image_filename", "prediction_index", "class_id", "class_name", "confidence",
            "x1", "y1", "x2", "y2", "inference_ms", "review_status"]
    _sheet(wb, "Detection Details",
           ["Image filename", "#", "Class ID", "Class name", "Confidence", "x1", "y1", "x2", "y2",
            "Inference (ms)", "Review status"],
           [[d.get(k) for k in keys] for d in details if d.get("prediction_index")])

    perf = [("Average inference (ms)", s["average_inference_time"]), ("Average FPS", s["average_fps"])]
    for label, key in (("preprocess", "preprocess_time"), ("model execution", "inference_time"),
                       ("postprocess", "postprocess_time")):
        values = [r[key] for r in results if r[key] is not None]
        if values:
            perf += [(f"Stored images: mean {label} (ms)", sum(values) / len(values)),
                     (f"Stored images: min {label} (ms)", min(values)),
                     (f"Stored images: max {label} (ms)", max(values))]
    _sheet(wb, "Performance Metrics", ["Metric", "Value"], [p for p in perf if p[1] is not None])

    ws = _sheet(wb, "Manual Review", ["Image filename", "Review status", "Note"],
                [(Path(r["image_path"]).name, r["review_status"], r["review_note"])
                 for r in results if not r["error"]])
    ws.append([])
    ws.append(["Manual review decisions (not ground truth)"])
    for status, count in review.items():
        ws.append([status, count])

    metrics = repo.evaluation(session_id)
    if metrics:
        ws = _sheet(wb, "Ground Truth Evaluation", ["Metric", "Value"],
                    [(m["metric_name"], m["metric_value"]) for m in metrics])
        ws.append([])
        ws.append(["Evaluation configuration"])
        for k, v in json.loads(metrics[0]["evaluation_configuration"]).items():
            ws.append([k, str(v)])
        report = repo.evaluation_report(session_id)
        if report:
            for kind, data in report["metrics"].items():
                cols = ["class_name", "gt", "tp", "fp", "fn", "precision", "recall", "f1", "ap50", "ap"]
                _sheet(wb, f"Per Class ({kind})",
                       ["Class", "GT", "TP", "FP", "FN", "Precision", "Recall", "F1", "AP@50", "AP@50:95"],
                       [[c[k] for k in cols] for c in data["per_class"]])
                labels = data["confusion_labels"]
                _sheet(wb, f"Confusion ({kind})", ["Predicted \\ Actual"] + labels,
                       [[labels[i]] + row for i, row in enumerate(data["confusion"])])

    path = unique_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
