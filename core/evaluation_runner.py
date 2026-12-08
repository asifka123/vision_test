"""Runs a loaded model over a labelled dataset and stores the evaluation as a session."""
import json
import logging
from pathlib import Path

from core.evaluation import Evaluator, box_iou, mask_iou
from core.ground_truth_loader import (LabelError, class_id_map, load_dataset_names,
                                      parse_label_file, scan_dataset)
from core.prediction import InferenceResult
from core.session_recorder import SessionRecorder
from utils.image_utils import read_image

log = logging.getLogger(__name__)


def run_evaluation(engine, repo, model_id, config, progress=None, checkpoint=None):
    """config keys: images, labels, data_yaml, conf, match_iou, nms_iou, collect_conf,
    missing_as_empty, save_images. checkpoint() returns False to cancel."""
    model = engine.model
    if model is None:
        raise ValueError("No model is loaded")
    names = model.get_class_names()
    id_map = class_id_map(load_dataset_names(config["data_yaml"]), names) if config.get("data_yaml") else None
    pairs, skipped = scan_dataset(config["images"], config.get("labels") or None,
                                  config.get("missing_as_empty", False))
    segment = model.task == "segment"
    evaluators = {"box": Evaluator(names, config["conf"], config["match_iou"])}
    if segment:
        evaluators["mask"] = Evaluator(names, config["conf"], config["match_iou"])
    recorder = SessionRecorder(repo, model_id, "evaluation", model.device, config["conf"],
                               config["nms_iou"], str(config["images"]), config.get("save_images", True))
    errors, status = [], "completed"
    try:
        for number, (image_path, label_path) in enumerate(pairs, 1):
            if checkpoint and not checkpoint():
                status = "cancelled"
                break
            try:
                image = read_image(image_path)
                h, w = image.shape[:2]
                truths = parse_label_file(label_path, w, h) if label_path else []
                if id_map is not None:
                    for t in truths:
                        if t.class_id not in id_map:
                            raise LabelError(f"class id {t.class_id} is not in the dataset YAML")
                        t.class_id = id_map[t.class_id]
                bad = {t.class_id for t in truths} - set(names)
                if bad:
                    raise LabelError(f"class id(s) {sorted(bad)} not present in the model")
                if segment and any(t.polygon is None for t in truths):
                    raise LabelError("segmentation evaluation needs polygon labels, found box labels")
                res = engine.predict(image, config.get("collect_conf", 0.001), config["nms_iou"])
                preds = res.predictions
                classes = [p.class_id for p in preds]
                confs = [p.confidence for p in preds]
                gt_classes = [t.class_id for t in truths]
                evaluators["box"].add_image(classes, confs, gt_classes,
                                            box_iou([p.bbox_xyxy for p in preds],
                                                    [t.bbox_xyxy for t in truths]))
                if segment:
                    evaluators["mask"].add_image(classes, confs, gt_classes,
                                                 mask_iou([p.segmentation_mask for p in preds],
                                                          [t.mask((h, w)) for t in truths]))
                shown = InferenceResult([p for p in preds if p.confidence >= config["conf"]],
                                        res.preprocess_ms, res.inference_ms, res.postprocess_ms)
                recorder.add_image(image_path, image, shown)
            except Exception as exc:
                log.warning("Evaluation failed for %s: %s", image_path, exc)
                errors.append(f"{Path(image_path).name}: {exc}")
                recorder.add_error(image_path, str(exc))
            if progress:
                progress(number, len(pairs), image_path)
        evaluated = evaluators["box"].images
        if status == "completed" and not evaluated:
            raise LabelError("No image could be evaluated. First problem: " + (errors[0] if errors else "none"))
        report = None
        if status == "completed":
            settings = {"images_folder": str(config["images"]), "labels_folder": str(config.get("labels") or "auto"),
                        "data_yaml": str(config.get("data_yaml") or "none (ids used directly)"),
                        "operating_confidence": config["conf"], "matching_iou": config["match_iou"],
                        "nms_iou": config["nms_iou"], "ap_collection_confidence": config.get("collect_conf", 0.001),
                        "max_detections": model.max_det, "ap_method": "101-point interpolation",
                        "missing_label_policy": "treated as empty" if config.get("missing_as_empty") else "skipped",
                        "images_evaluated": evaluated, "images_skipped_no_label": skipped,
                        "images_failed": len(errors)}
            report = {"config": settings, "metrics": {k: e.compute() for k, e in evaluators.items()},
                      "errors": errors[:200]}
            (recorder.folder / "evaluation.json").write_text(json.dumps(report, indent=2), "utf-8")
            flat = {f"{kind} {name}": value for kind, data in report["metrics"].items()
                    for name, value in data["overall"].items()}
            repo.save_evaluation(recorder.session_id, flat, settings)
    except Exception:
        recorder.finish("failed")
        raise
    recorder.finish(status)
    return recorder.session_id, report
