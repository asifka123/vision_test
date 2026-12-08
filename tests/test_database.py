from pathlib import Path

import numpy as np

from core.prediction import InferenceResult, Mask, Prediction
from core.session_recorder import SessionRecorder
from database.db_manager import DatabaseManager
from database.repositories import Repository


def sample(repo, model_id, tmp_path):
    mask = np.zeros((40, 40), bool)
    mask[5:15, 5:15] = True
    result = InferenceResult([Prediction(0, "a", 0.8, (5, 5, 15, 15), Mask.from_full(mask))], 1, 10, 2)
    rec = SessionRecorder(repo, model_id, "batch", "cpu", 0.25, 0.45)
    rid = rec.add_image(tmp_path / "x.png", np.zeros((40, 40, 3), np.uint8), result)
    rec.add_error("broken.jpg", "Invalid image")
    rec.finish()
    return rec.session_id, rid


def test_roundtrip_persists_across_reopen(repo, model_id, tmp_path):
    sid, rid = sample(repo, model_id, tmp_path)
    repo.set_review(rid, "Correct", "ok")
    again = Repository(DatabaseManager(repo.db.path), repo.data_dir)
    s = again.session(sid)
    assert (s["image_count"], s["prediction_count"], s["average_inference_time"]) == (1, 1, 10)
    assert again.result(rid)["review_note"] == "ok"
    assert again.predictions(rid)[0].segmentation_mask.area == 100
    assert again.review_counts(sid)["Correct"] == 1
    assert len(again.results(sid, class_name="a", min_conf=0.9)) == 0


def test_delete_cascades(repo, model_id, tmp_path):
    sid, rid = sample(repo, model_id, tmp_path)
    folder = Path(repo.session(sid)["session_dir"])
    repo.delete_session(sid)
    assert not folder.exists() and repo.result(rid) is None and repo.prediction_rows() == []
