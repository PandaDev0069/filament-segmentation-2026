"""Check the orientation, counts and complete coloring of exported pixel errors."""
from pathlib import Path
import json

import numpy as np
import pytest


@pytest.fixture(scope="module")
def views():
    path = Path(__file__).resolve().parents[1] / "Final/solar-filament-all-707-evaluation.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {}
    for cell in notebook["cells"]:
        if set(cell.get("metadata", {}).get("tags", [])) & {"full-eval-definitions", "full-worker-definitions"}:
            exec("".join(cell["source"]), namespace)
    return namespace


def test_four_states_and_orientation(views):
    prediction = np.array([[1, 1], [0, 0]], bool)
    truth = np.array([[1, 0], [1, 0]], bool)
    rgb, counts = views["confusion_rgb707"](prediction, truth)
    assert counts == {"TP": 1, "FP": 1, "TN": 1, "FN": 1}
    colors = views["CONFUSION_COLORS707"]
    np.testing.assert_array_equal(rgb, [[colors["TP"], colors["FP"]], [colors["FN"], colors["TN"]]])
    assert len(set(map(tuple, rgb.reshape(-1, 3)))) == 4


def test_swapping_prediction_and_truth_swaps_fp_fn(views):
    prediction = np.array([[1, 1, 1], [0, 0, 0]], bool)
    truth = np.array([[1, 0, 0], [1, 0, 0]], bool)
    _, forward = views["confusion_rgb707"](prediction, truth)
    _, backward = views["confusion_rgb707"](truth, prediction)
    assert forward == {"TP": 1, "FP": 2, "TN": 2, "FN": 1}
    assert forward["FP"] == backward["FN"] and forward["FN"] == backward["FP"]
    assert forward["TP"] == backward["TP"] and forward["TN"] == backward["TN"]


def test_background_and_shape_validation(views):
    blank = np.zeros((3, 5), bool)
    rgb, counts = views["confusion_rgb707"](blank, blank)
    assert counts == {"TP": 0, "FP": 0, "TN": 15, "FN": 0}
    assert (rgb == views["CONFUSION_COLORS707"]["TN"]).all()
    with pytest.raises(ValueError, match="2-D"):
        views["confusion_rgb707"](blank, np.zeros((4, 5), bool))
    with pytest.raises(ValueError, match="2-D"):
        views["confusion_rgb707"](np.zeros((3, 5, 3)), np.zeros((3, 5, 3)))
