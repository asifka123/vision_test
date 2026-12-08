import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.db_manager import DatabaseManager
from database.repositories import Repository
from core.prediction import ModelInfo


def make_onnx(path, outputs, meta=None, size=64):
    """A tiny real ONNX graph that returns fixed tensors, to test decoding exactly."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, outs = [], []
    for i, array in enumerate(outputs):
        array = array.astype(np.float32)
        nodes.append(helper.make_node("Constant", [], [f"out{i}"], value=numpy_helper.from_array(array)))
        outs.append(helper.make_tensor_value_info(f"out{i}", TensorProto.FLOAT, array.shape))
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])
    model = helper.make_model(helper.make_graph(nodes, "g", [inp], outs),
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    for k, v in (meta or {}).items():
        entry = model.metadata_props.add()
        entry.key, entry.value = k, str(v)
    onnx.save(model, str(path))
    return str(path)


META = {"author": "Ultralytics", "task": "detect", "names": "{0: 'a', 1: 'b'}", "imgsz": "[64, 64]"}


def raw_output(rows, nc=2, nm=0, anchors=20):
    """rows: (cx, cy, w, h, class, score[, coeffs])"""
    out = np.zeros((1, 4 + nc + nm, anchors), np.float32)
    for i, row in enumerate(rows):
        cx, cy, w, h, cls, score, *coeffs = row
        out[0, :4, i] = cx, cy, w, h
        out[0, 4 + cls, i] = score
        if nm:
            out[0, 4 + nc:, i] = coeffs
    return out


@pytest.fixture
def repo(tmp_path):
    return Repository(DatabaseManager(tmp_path / "database" / "history.db"), tmp_path)


@pytest.fixture
def model_id(repo):
    return repo.add_model("m", ModelInfo("m.onnx", "onnx", "detect", {0: "a", 1: "b"}), {})
