import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core.prediction import Mask, Prediction
from utils.file_utils import unique_path
from utils.image_utils import read_image, write_image

REVIEW_STATES = ("Unreviewed", "Correct", "Incorrect", "Needs Review")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Repository:
    def __init__(self, db, data_dir):
        self.db = db
        self.data_dir = Path(data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _rows(self, sql, args=()):
        with self.db.connect() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def _exec(self, sql, args=()):
        with self.db.connect() as c:
            return c.execute(sql, args).lastrowid

    # ---- models
    def add_model(self, name, info, options) -> int:
        return self._exec(
            "INSERT INTO Models(model_name, model_path, model_format, model_task, class_names,"
            " options, input_info, created_at, last_used_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (name, info.path, info.format, info.task, json.dumps(info.class_names),
             json.dumps(options), info.input_info, now(), now()))

    def models(self):
        return self._rows("SELECT * FROM Models WHERE removed=0 ORDER BY last_used_at DESC, model_id DESC")

    def model(self, model_id):
        rows = self._rows("SELECT * FROM Models WHERE model_id=?", (model_id,))
        return rows[0] if rows else None

    def touch_model(self, model_id):
        self._exec("UPDATE Models SET last_used_at=? WHERE model_id=?", (now(), model_id))

    def remove_model(self, model_id):
        # Kept in the table so that old sessions still show which model produced them.
        self._exec("UPDATE Models SET removed=1 WHERE model_id=?", (model_id,))

    # ---- sessions
    def create_session(self, model_id, session_type, device, confidence, iou, dataset_path="") -> int:
        sid = self._exec(
            "INSERT INTO TestSessions(model_id, session_type, start_time, device, status,"
            " dataset_path, confidence, iou) VALUES(?,?,?,?,?,?,?,?)",
            (model_id, session_type, now(), device, "running", dataset_path, confidence, iou))
        folder = unique_path(self.sessions_dir / f"session_{sid:03d}")
        for sub in ("original_images", "predictions", "screenshots"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        self._exec("UPDATE TestSessions SET session_dir=? WHERE session_id=?", (str(folder), sid))
        return sid

    def add_result(self, session_id, image_path, result=None, shape=(0, 0), prediction_path="", error=None) -> int:
        folder = Path(self.session(session_id)["session_dir"])
        preds = result.predictions if result else []
        with self.db.connect() as c:
            rid = c.execute(
                "INSERT INTO ImageResults(session_id, image_path, prediction_path, prediction_count,"
                " inference_time, preprocess_time, postprocess_time, width, height, error)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (session_id, str(image_path), str(prediction_path), len(preds),
                 result.inference_ms if result else None, result.preprocess_ms if result else None,
                 result.postprocess_ms if result else None, shape[1], shape[0], error)).lastrowid
            for i, p in enumerate(preds):
                ref = None
                m = p.segmentation_mask
                if m is not None:
                    name = f"masks/r{rid}_{i}.png"
                    write_image(folder / name, m.data.astype(np.uint8) * 255)
                    ref = json.dumps({"file": name, "x": m.x, "y": m.y, "shape": list(m.full_shape)})
                c.execute(
                    "INSERT INTO PredictionDetails(result_id, class_id, class_name, confidence,"
                    " bbox_coordinates, mask_reference) VALUES(?,?,?,?,?,?)",
                    (rid, p.class_id, p.class_name, p.confidence, json.dumps(list(p.bbox_xyxy)), ref))
        return rid

    def finish_session(self, session_id, status="completed", average_fps=None,
                       average_inference=None, frames=None):
        with self.db.connect() as c:
            row = c.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(prediction_count),0) p, AVG(inference_time) t"
                " FROM ImageResults WHERE session_id=? AND error IS NULL", (session_id,)).fetchone()
            c.execute(
                "UPDATE TestSessions SET end_time=?, status=?, image_count=?, prediction_count=?,"
                " average_inference_time=?, average_fps=?, frames_processed=? WHERE session_id=?",
                (now(), status, row["n"], row["p"],
                 average_inference if average_inference is not None else row["t"],
                 average_fps, frames, session_id))
        session = self.session(session_id)
        folder = Path(session["session_dir"])
        if folder.is_dir():
            payload = {"session": session, "review": self.review_counts(session_id),
                       "metrics": self.evaluation(session_id)}
            (folder / "session.json").write_text(json.dumps(payload, indent=2, default=str), "utf-8")

    def recover_interrupted(self):
        for s in self._rows("SELECT session_id FROM TestSessions WHERE status='running'"):
            self.finish_session(s["session_id"], status="interrupted")

    SESSION_SQL = ("SELECT s.*, m.model_name, m.model_path, m.model_format, m.model_task"
                   " FROM TestSessions s LEFT JOIN Models m USING(model_id)")

    def sessions(self):
        return self._rows(self.SESSION_SQL + " ORDER BY s.session_id DESC")

    def session(self, session_id):
        rows = self._rows(self.SESSION_SQL + " WHERE s.session_id=?", (session_id,))
        return rows[0] if rows else None

    def delete_session(self, session_id):
        s = self.session(session_id)
        if not s:
            return
        self._exec("DELETE FROM TestSessions WHERE session_id=?", (session_id,))
        folder = Path(s["session_dir"] or "")
        # Only ever remove folders this application created.
        if folder.name.startswith("session_") and folder.is_dir() \
                and folder.resolve().parent == self.sessions_dir.resolve():
            shutil.rmtree(folder, ignore_errors=True)

    # ---- results
    def results(self, session_id=None, class_name=None, min_conf=0.0, max_conf=1.0,
                status=None, filename=""):
        sql, args = "SELECT r.* FROM ImageResults r WHERE 1=1", []
        if session_id:
            sql += " AND r.session_id=?"
            args.append(session_id)
        if status:
            sql += " AND r.review_status=?"
            args.append(status)
        if class_name or min_conf > 0 or max_conf < 1:
            sql += (" AND EXISTS(SELECT 1 FROM PredictionDetails p WHERE p.result_id=r.result_id"
                    " AND p.confidence BETWEEN ? AND ?")
            args += [min_conf, max_conf]
            if class_name:
                sql += " AND p.class_name=?"
                args.append(class_name)
            sql += ")"
        rows = self._rows(sql + " ORDER BY r.result_id", args)
        if filename:
            rows = [r for r in rows if filename.lower() in Path(r["image_path"]).name.lower()]
        return rows

    def result(self, result_id):
        rows = self._rows("SELECT * FROM ImageResults WHERE result_id=?", (result_id,))
        return rows[0] if rows else None

    def prediction_rows(self, session_id=None):
        sql = ("SELECT p.*, r.image_path, r.session_id, r.inference_time, r.review_status"
               " FROM PredictionDetails p JOIN ImageResults r USING(result_id)")
        args = ()
        if session_id:
            sql += " WHERE r.session_id=?"
            args = (session_id,)
        return self._rows(sql + " ORDER BY p.prediction_id", args)

    def predictions(self, result_id):
        row = self.result(result_id)
        if not row:
            return []
        folder = Path(self.session(row["session_id"])["session_dir"])
        out = []
        for p in self._rows("SELECT * FROM PredictionDetails WHERE result_id=? ORDER BY prediction_id",
                            (result_id,)):
            mask = None
            if p["mask_reference"]:
                ref = json.loads(p["mask_reference"])
                try:
                    data = read_image(folder / ref["file"])
                    mask = Mask(cv2.cvtColor(data, cv2.COLOR_BGR2GRAY) > 127, ref["x"], ref["y"],
                                tuple(ref["shape"]))
                except Exception:
                    mask = None  # missing mask file: the box is still shown
            out.append(Prediction(p["class_id"], p["class_name"], p["confidence"],
                                  tuple(json.loads(p["bbox_coordinates"])), mask,
                                  row["inference_time"] or 0.0))
        return out

    def set_review(self, result_id, status, note=""):
        if status not in REVIEW_STATES:
            raise ValueError(f"Unknown review status {status}")
        self._exec("UPDATE ImageResults SET review_status=?, review_note=? WHERE result_id=?",
                   (status, note, result_id))

    def review_counts(self, session_id=None):
        sql, args = "SELECT review_status s, COUNT(*) n FROM ImageResults WHERE error IS NULL", ()
        if session_id:
            sql += " AND session_id=?"
            args = (session_id,)
        counts = {s: 0 for s in REVIEW_STATES}
        counts.update({r["s"]: r["n"] for r in self._rows(sql + " GROUP BY review_status", args)})
        return counts

    # ---- evaluation
    def save_evaluation(self, session_id, metrics: dict, config: dict):
        cfg = json.dumps(config)
        with self.db.connect() as c:
            c.executemany(
                "INSERT INTO EvaluationResults(session_id, metric_name, metric_value,"
                " evaluation_configuration) VALUES(?,?,?,?)",
                [(session_id, k, v, cfg) for k, v in metrics.items()])

    def evaluation(self, session_id):
        return self._rows("SELECT * FROM EvaluationResults WHERE session_id=? ORDER BY evaluation_id",
                          (session_id,))

    def evaluation_report(self, session_id):
        s = self.session(session_id)
        path = Path(s["session_dir"] or "") / "evaluation.json" if s else None
        if path and path.is_file():
            return json.loads(path.read_text("utf-8"))
        return None

    # ---- dashboard
    def stats(self):
        one = self._rows(
            "SELECT (SELECT COUNT(*) FROM Models WHERE removed=0) models,"
            " (SELECT COUNT(*) FROM ImageResults r JOIN TestSessions s USING(session_id)"
            "   WHERE r.error IS NULL AND s.session_type!='live') images,"
            " (SELECT COUNT(*) FROM TestSessions) sessions,"
            " (SELECT COUNT(*) FROM TestSessions WHERE session_type='live') live,"
            " (SELECT SUM(average_inference_time*COALESCE(frames_processed,image_count)) /"
            "   SUM(COALESCE(frames_processed,image_count)) FROM TestSessions"
            "   WHERE average_inference_time IS NOT NULL) avg_ms")[0]
        one["by_day"] = self._rows("SELECT substr(start_time,1,10) day, COUNT(*) n FROM TestSessions"
                                   " GROUP BY day ORDER BY day DESC LIMIT 14")[::-1]
        one["by_class"] = self._rows("SELECT class_name, COUNT(*) n FROM PredictionDetails"
                                     " GROUP BY class_name ORDER BY n DESC LIMIT 12")
        one["session_times"] = self._rows(
            "SELECT session_id, average_inference_time t FROM TestSessions"
            " WHERE average_inference_time IS NOT NULL ORDER BY session_id DESC LIMIT 30")[::-1]
        return one
