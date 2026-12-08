import sqlite3
from contextlib import contextmanager
from pathlib import Path

# Append new scripts to migrate; never edit an existing one.
MIGRATIONS = [
    """
    CREATE TABLE Models(
        model_id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT NOT NULL,
        model_path TEXT NOT NULL, model_format TEXT NOT NULL, model_task TEXT NOT NULL,
        class_names TEXT NOT NULL, options TEXT NOT NULL DEFAULT '{}',
        input_info TEXT, created_at TEXT NOT NULL, last_used_at TEXT,
        removed INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE TestSessions(
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_id INTEGER REFERENCES Models(model_id),
        session_type TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT,
        image_count INTEGER NOT NULL DEFAULT 0, prediction_count INTEGER NOT NULL DEFAULT 0,
        average_inference_time REAL, average_fps REAL, device TEXT, status TEXT NOT NULL,
        dataset_path TEXT, session_dir TEXT, confidence REAL, iou REAL, frames_processed INTEGER);
    CREATE TABLE ImageResults(
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL REFERENCES TestSessions(session_id) ON DELETE CASCADE,
        image_path TEXT NOT NULL, prediction_path TEXT, prediction_count INTEGER NOT NULL DEFAULT 0,
        inference_time REAL, preprocess_time REAL, postprocess_time REAL,
        width INTEGER, height INTEGER, error TEXT,
        review_status TEXT NOT NULL DEFAULT 'Unreviewed', review_note TEXT NOT NULL DEFAULT '');
    CREATE TABLE PredictionDetails(
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        result_id INTEGER NOT NULL REFERENCES ImageResults(result_id) ON DELETE CASCADE,
        class_id INTEGER NOT NULL, class_name TEXT NOT NULL, confidence REAL NOT NULL,
        bbox_coordinates TEXT NOT NULL, mask_reference TEXT);
    CREATE TABLE EvaluationResults(
        evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL REFERENCES TestSessions(session_id) ON DELETE CASCADE,
        metric_name TEXT NOT NULL, metric_value REAL, evaluation_configuration TEXT NOT NULL);
    CREATE INDEX idx_results_session ON ImageResults(session_id);
    CREATE INDEX idx_predictions_result ON PredictionDetails(result_id);
    CREATE INDEX idx_predictions_class ON PredictionDetails(class_name, confidence);
    CREATE INDEX idx_eval_session ON EvaluationResults(session_id);
    """,
]


class DatabaseManager:
    """Opens a short-lived connection per operation, so it is safe across threads."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self):
        with self.connect() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise RuntimeError("history.db was created by a newer version of Vision TestBench")
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                conn.executescript(f"BEGIN;{script}PRAGMA user_version = {number};COMMIT;")
