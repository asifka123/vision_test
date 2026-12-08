import numpy as np
import pytest

from conftest import META, make_onnx, raw_output
from core.base_model import ModelError
from core.inference_engine import InferenceEngine, create_adapter


def test_unsupported_format():
    with pytest.raises(ModelError, match="Unsupported model format"):
        create_adapter("model.tflite")


@pytest.mark.parametrize("suffix", [".pt", ".onnx"])
def test_invalid_file(tmp_path, suffix):
    bad = tmp_path / f"bad{suffix}"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelError):
        InferenceEngine().load(bad)


def test_unknown_layout_is_rejected(tmp_path):
    path = make_onnx(tmp_path / "v5.onnx", [np.zeros((1, 20, 7))], META)
    with pytest.raises(ModelError, match="does not match"):
        InferenceEngine().load(path)


def test_foreign_model_needs_explicit_decoder(tmp_path):
    path = make_onnx(tmp_path / "x.onnx", [raw_output([])])
    with pytest.raises(ModelError, match="class-name"):
        InferenceEngine().load(path)
    with pytest.raises(ModelError, match="unknown"):
        InferenceEngine().load(path, task="detect", class_names={0: "a", 1: "b"})
    InferenceEngine().load(path, task="detect", decoder="raw", class_names={0: "a", 1: "b"})


def test_failed_load_keeps_previous_model(tmp_path):
    engine = InferenceEngine()
    good = engine.load(make_onnx(tmp_path / "g.onnx", [raw_output([])], META))
    with pytest.raises(ModelError):
        engine.load(tmp_path / "missing.onnx")
    assert engine.model is good
