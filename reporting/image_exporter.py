import logging
from pathlib import Path

from core.visualization import draw_predictions
from utils.file_utils import safe_name, unique_path
from utils.image_utils import read_image, write_image

log = logging.getLogger(__name__)


def export_annotated(repo, session_id, folder):
    """Returns (number written, list of problems). Missing originals are reported, not fatal."""
    folder = unique_path(Path(folder) / f"session_{session_id:03d}_annotated")
    folder.mkdir(parents=True)
    written, problems = 0, []
    for r in repo.results(session_id):
        if r["error"]:
            continue
        name = Path(r["image_path"]).name
        try:
            image = read_image(r["image_path"])
            if (image.shape[1], image.shape[0]) != (r["width"], r["height"]):
                raise ValueError("image size changed since it was tested")
            out = unique_path(folder / f"{safe_name(Path(name).stem)}_pred.jpg")
            write_image(out, draw_predictions(image, repo.predictions(r["result_id"])))
            written += 1
        except Exception as exc:
            log.warning("Export of %s failed: %s", name, exc)
            problems.append(f"{name}: {exc}")
    return written, problems
