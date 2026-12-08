"""Detection / segmentation evaluation against ground truth.

* Matching: per image and class, predictions in descending confidence each take the
  unmatched ground truth with the highest IoU >= threshold (one-to-one).
* AP: 101-point interpolated area under the precision-recall curve (COCO style),
  computed from all predictions above the low collection threshold.
* mAP@50:95: mean over IoU 0.50:0.05:0.95. Classes without ground truth are excluded.
* Precision / recall / F1 / TP / FP / FN: at the operating confidence and match IoU.
Values that are undefined are reported as None, never as zero.
"""
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a, b) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clip(0).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]).clip(0) * (x[:, 3] - x[:, 1]).clip(0)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def mask_iou(a: list, b: list) -> np.ndarray:
    return np.array([[x.iou(y) for y in b] for x in a], float).reshape(len(a), len(b))


def greedy_match(iou: np.ndarray, threshold: float) -> list:
    """iou rows are predictions already sorted by confidence. Returns gt index or -1."""
    used = np.zeros(iou.shape[1], bool)
    out = []
    for row in iou:
        candidates = np.where(~used, row, -1.0)
        j = int(candidates.argmax()) if candidates.size else -1
        if j >= 0 and candidates[j] >= threshold - 1e-9:
            used[j] = True
            out.append(j)
        else:
            out.append(-1)
    return out


def average_precision(conf, correct, n_gt):
    """Returns (ap, recall array, precision array)."""
    if n_gt == 0:
        return None, np.array([]), np.array([])
    if len(conf) == 0:
        return 0.0, np.array([]), np.array([])
    order = np.argsort(-np.asarray(conf), kind="stable")
    hits = np.asarray(correct, bool)[order]
    tp = np.cumsum(hits)
    recall = tp / n_gt
    precision = tp / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, points - 1e-12, side="left")
    values = np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0.0)
    return float(values.mean()), recall, precision


def _ratio(a, b):
    return a / b if b else None


def _f1(tp, fp, fn):
    return _ratio(2 * tp, 2 * tp + fp + fn)


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


class Evaluator:
    def __init__(self, class_names: dict, conf=0.25, match_iou=0.5):
        self.names = dict(class_names)
        self.conf = conf
        self.match_iou = match_iou
        self.thresholds = np.append(IOU_THRESHOLDS, match_iou)
        self.n_gt = {}
        self.records = {}  # class -> list of (confidence, bool[11], matched iou at match_iou)
        ids = sorted(self.names)
        self.index = {c: i for i, c in enumerate(ids)}
        self.labels = [self.names[c] for c in ids] + ["background"]
        self.confusion = np.zeros((len(self.labels),) * 2, int)  # [predicted, actual]
        self.images = 0

    def add_image(self, pred_classes, pred_conf, gt_classes, iou: np.ndarray):
        """iou has shape (n_predictions, n_ground_truth), box or mask based."""
        pred_classes = np.asarray(pred_classes, int)
        pred_conf = np.asarray(pred_conf, float)
        gt_classes = np.asarray(gt_classes, int)
        unknown = set(gt_classes.tolist()) - set(self.names)
        if unknown:
            raise ValueError(f"Label class id(s) {sorted(unknown)} not present in the model")
        iou = np.asarray(iou, float).reshape(len(pred_classes), len(gt_classes))
        self.images += 1
        for c in gt_classes.tolist():
            self.n_gt[c] = self.n_gt.get(c, 0) + 1
        order = np.argsort(-pred_conf, kind="stable")
        for c in set(pred_classes.tolist()):
            p = order[pred_classes[order] == c]
            g = np.flatnonzero(gt_classes == c)
            sub = iou[np.ix_(p, g)]
            matches = [greedy_match(sub, t) for t in self.thresholds]
            for k, i in enumerate(p):
                flags = np.array([m[k] >= 0 for m in matches])
                j = matches[-1][k]
                self.records.setdefault(c, []).append(
                    (float(pred_conf[i]), flags, float(sub[k, j]) if j >= 0 else None))
        # Confusion matrix: class-agnostic matching at the operating point.
        p = order[pred_conf[order] >= self.conf]
        matches = greedy_match(iou[p], self.match_iou)
        bg = len(self.labels) - 1
        for i, j in zip(p, matches):
            actual = self.index[int(gt_classes[j])] if j >= 0 else bg
            self.confusion[self.index[int(pred_classes[i])], actual] += 1
        for j in set(range(len(gt_classes))) - set(matches):
            self.confusion[bg, self.index[int(gt_classes[j])]] += 1

    def compute(self) -> dict:
        per_class, curves, matched = [], {}, []
        for c in sorted(set(self.n_gt) | set(self.records)):
            rec = self.records.get(c, [])
            n_gt = self.n_gt.get(c, 0)
            conf = np.array([r[0] for r in rec])
            flags = np.array([r[1] for r in rec], bool).reshape(len(rec), len(self.thresholds))
            aps = [average_precision(conf, flags[:, t], n_gt)[0] for t in range(10)]
            _, recall, precision = average_precision(conf, flags[:, 0], n_gt)
            op = conf >= self.conf
            tp = int(flags[op, -1].sum())
            fp = int(op.sum()) - tp
            fn = n_gt - tp
            matched += [r[2] for r in rec if r[0] >= self.conf and r[2] is not None]
            if not n_gt and not tp and not fp:
                continue  # only sub-threshold noise for a class absent from the labels
            per_class.append({"class_id": c, "class_name": self.names[c], "gt": n_gt,
                              "tp": tp, "fp": fp, "fn": fn,
                              "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, n_gt),
                              "f1": _f1(tp, fp, fn),
                              "ap50": aps[0], "ap": None if n_gt == 0 else float(np.mean(aps))})
            if n_gt and len(recall):
                step = max(1, len(recall) // 500)
                curves[self.names[c]] = {"recall": recall[::step].tolist(),
                                         "precision": precision[::step].tolist()}
        tp, fp, fn = (sum(c[k] for c in per_class) for k in ("tp", "fp", "fn"))
        overall = {"TP": tp, "FP": fp, "FN": fn,
                   "Precision": _ratio(tp, tp + fp), "Recall": _ratio(tp, tp + fn),
                   "F1": _f1(tp, fp, fn),
                   "mAP@50": _mean(c["ap50"] for c in per_class),
                   "mAP@50:95": _mean(c["ap"] for c in per_class),
                   "Mean matched IoU": _mean(matched)}
        return {"overall": overall, "per_class": per_class, "curves": curves,
                "confusion": self.confusion.tolist(), "confusion_labels": self.labels}
