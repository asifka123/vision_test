import numpy as np
import pytest

from conftest import META, make_onnx, raw_output
from core.inference_engine import InferenceEngine
from core.prediction import Mask


def test_raw_decode_nms_and_coordinate_restore(tmp_path):
    rows = [(32, 32, 20, 10, 0, 0.9), (33, 32, 20, 10, 0, 0.8), (32, 32, 20, 10, 1, 0.7), (5, 5, 4, 4, 0, 0.1)]
    engine = InferenceEngine()
    engine.load(make_onnx(tmp_path / "m.onnx", [raw_output(rows)], META))
    # 128x64 image into 64x64: scale 0.5, 16 px padding top and bottom
    res = engine.predict(np.zeros((64, 128, 3), np.uint8), 0.25, 0.5)
    assert [(p.class_id, round(p.confidence, 2)) for p in res.predictions] == [(0, 0.9), (1, 0.7)]
    assert res.predictions[0].bbox_xyxy == pytest.approx((44, 22, 84, 42))


def test_nms_layout_is_not_suppressed_again(tmp_path):
    out = np.zeros((1, 5, 6), np.float32)
    out[0, 0] = out[0, 1] = (10, 10, 30, 30, 0.9, 1)
    meta = dict(META, args="{'nms': True}")
    engine = InferenceEngine()
    engine.load(make_onnx(tmp_path / "n.onnx", [out], meta))
    assert len(engine.predict(np.zeros((64, 64, 3), np.uint8)).predictions) == 2


def test_segmentation_mask_is_restored(tmp_path):
    proto = np.full((1, 1, 16, 16), -5.0)
    proto[0, 0, :, :8] = 5.0
    det = raw_output([(32, 32, 32, 16, 0, 0.9, 1.0)], nm=1)
    engine = InferenceEngine()
    engine.load(make_onnx(tmp_path / "s.onnx", [det, proto], dict(META, task="segment")))
    p = engine.predict(np.zeros((128, 128, 3), np.uint8)).predictions[0]
    full = p.segmentation_mask.to_full()
    assert full.shape == (128, 128)
    assert full[64, 40] and not full[64, 90] and not full[10, 40]


def test_mask_iou():
    a, b = np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    a[0:4, 0:4] = True
    b[0:4, 2:6] = True
    assert Mask.from_full(a).iou(Mask.from_full(b)) == pytest.approx(8 / 24)
