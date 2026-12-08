import numpy as np

from core.prediction import Mask, Prediction
from core.visualization import draw_predictions
from utils.image_utils import ImageError, read_image, write_image
import pytest


def test_draw_does_not_modify_input_and_respects_filter():
    image = np.zeros((100, 120, 3), np.uint8)
    mask = np.zeros((100, 120), bool)
    mask[30:60, 30:60] = True
    preds = [Prediction(1, "x", 0.5, (30, 30, 60, 60), Mask.from_full(mask))]
    assert draw_predictions(image, preds).any()
    assert not image.any()
    assert not draw_predictions(image, preds, hidden={1}).any()


def test_unicode_path_and_invalid_image(tmp_path):
    path = tmp_path / "ü_测试.png"
    write_image(path, np.full((5, 5, 3), 7, np.uint8))
    assert read_image(path)[0, 0, 0] == 7
    bad = tmp_path / "bad.jpg"
    bad.write_text("nope")
    with pytest.raises(ImageError):
        read_image(bad)
