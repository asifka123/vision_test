import json
from pathlib import Path

import pandas as pd

from utils.file_utils import unique_path

COLUMNS = ["session_id", "model_name", "test_date", "dataset", "image_filename", "image_path",
           "prediction_index", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2",
           "inference_ms", "review_status", "review_note", "error"]


def detail_rows(repo, session_id):
    """One row per detection; images without detections (or with errors) still get a row."""
    s = repo.session(session_id)
    if not s:
        raise ValueError(f"Session {session_id} no longer exists")
    by_result = {}
    for p in repo.prediction_rows(session_id):
        by_result.setdefault(p["result_id"], []).append(p)
    rows = []
    for r in repo.results(session_id):
        base = dict(session_id=session_id, model_name=s["model_name"], test_date=s["start_time"],
                    dataset=s["dataset_path"], image_filename=Path(r["image_path"]).name,
                    image_path=r["image_path"], inference_ms=r["inference_time"],
                    review_status=r["review_status"], review_note=r["review_note"], error=r["error"])
        preds = by_result.get(r["result_id"], [])
        if not preds:
            rows.append(base)
        for i, p in enumerate(preds, 1):
            box = json.loads(p["bbox_coordinates"])
            rows.append(dict(base, prediction_index=i, class_id=p["class_id"],
                             class_name=p["class_name"], confidence=p["confidence"],
                             x1=box[0], y1=box[1], x2=box[2], y2=box[3]))
    return rows


def _no_formula(v):
    # Stop spreadsheet programs from executing text that looks like a formula.
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v


def export_csv(repo, session_id, path, overwrite=False) -> Path:
    path = Path(path) if overwrite else unique_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{k: _no_formula(v) for k, v in row.items()}
                          for row in detail_rows(repo, session_id)], columns=COLUMNS)
    for col in ("prediction_index", "class_id"):
        frame[col] = frame[col].astype("Int64")
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path
