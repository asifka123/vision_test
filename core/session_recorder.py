"""Writes the results of a test run to the database and the session folder."""
from pathlib import Path

from core.visualization import draw_predictions
from utils.file_utils import safe_name, unique_path
from utils.image_utils import write_image


class SessionRecorder:
    def __init__(self, repo, model_id, session_type, device, conf, iou, dataset_path="",
                 save_images=True):
        self.repo = repo
        self.save_images = save_images
        self.session_id = repo.create_session(model_id, session_type, device, conf, iou, dataset_path)
        self.folder = Path(repo.session(self.session_id)["session_dir"])

    def add_image(self, path, image, result) -> int:
        """Record a file on disk. The original is referenced, not copied."""
        saved = ""
        if self.save_images:
            saved = unique_path(self.folder / "predictions" / f"{safe_name(Path(path).stem)}_pred.jpg")
            write_image(saved, draw_predictions(image, result.predictions))
        return self.repo.add_result(self.session_id, path, result, image.shape[:2], saved)

    def add_frame(self, frame, result, label="frame") -> int:
        """Record a captured camera frame, which only exists if we save it."""
        original = unique_path(self.folder / "original_images" / f"{label}.png")
        write_image(original, frame)
        annotated = unique_path(self.folder / "predictions" / f"{original.stem}_pred.jpg")
        write_image(annotated, draw_predictions(frame, result.predictions))
        return self.repo.add_result(self.session_id, original, result, frame.shape[:2], annotated)

    def add_error(self, path, message):
        self.repo.add_result(self.session_id, path, error=message)

    def finish(self, status="completed", **kwargs):
        from reporting.csv_exporter import export_csv
        self.repo.finish_session(self.session_id, status, **kwargs)
        export_csv(self.repo, self.session_id, self.folder / "results.csv", overwrite=True)
