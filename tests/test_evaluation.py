import numpy as np
import pytest

from core.evaluation import Evaluator, average_precision, box_iou, greedy_match
from core.ground_truth_loader import LabelError, parse_label_file


def test_one_to_one_matching():
    gt = [(0, 0, 10, 10)]
    iou = box_iou([(0, 0, 10, 10), (0, 0, 10, 10)], gt)
    assert greedy_match(iou, 0.5) == [0, -1]


def test_perfect_and_half():
    e = Evaluator({0: "a"})
    e.add_image([0], [0.9], [0, 0], box_iou([(0, 0, 10, 10)], [(0, 0, 10, 10), (50, 50, 60, 60)]))
    m = e.compute()["overall"]
    assert (m["TP"], m["FP"], m["FN"]) == (1, 0, 1)
    assert m["Precision"] == 1 and m["Recall"] == 0.5
    assert m["mAP@50"] == pytest.approx(51 / 101)


def test_ap_ranking_matters():
    assert average_precision([0.9, 0.8], [True, False], 1)[0] == pytest.approx(1.0)
    assert average_precision([0.9, 0.8], [False, True], 1)[0] == pytest.approx(0.5)


def test_empty_cases():
    e = Evaluator({0: "a"})
    e.add_image([], [], [], np.zeros((0, 0)))
    m = e.compute()["overall"]
    assert m["Precision"] is None and m["Recall"] is None and m["mAP@50"] is None
    e.add_image([0], [0.9], [], np.zeros((1, 0)))
    assert e.compute()["overall"]["FP"] == 1
    assert e.confusion[0, 1] == 1


def test_labels(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.5 0.1 0.5 0.5\n")
    box, poly = parse_label_file(f, 100, 200)
    assert box.bbox_xyxy == pytest.approx((40, 60, 60, 140))
    assert poly.polygon is not None and poly.bbox_xyxy == pytest.approx((10, 20, 50, 100))
    f.write_text("0 5 5 1 1")
    with pytest.raises(LabelError):
        parse_label_file(f, 10, 10)
