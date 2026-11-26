"""Meaningful boundary and whole-component checks for the combined experiment."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def experiment_ns():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("postfilter_builder", root / "Final/build_postfilter_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_namespace()


def test_all_rules_reject_whole_components_and_preserve_native_geometry(experiment_ns):
    binary = np.zeros((100, 100), bool)
    binary[40:42, 40:42] = True  # exactly minimum area, retained
    binary[45:47, 45:48] = True  # exactly maximum area and maximum span, retained
    binary[50, 50] = True  # too small
    binary[55:58, 55:58] = True  # area too large
    binary[60, 45:49] = True  # area acceptable, span too large
    binary[49:51, 76:79] = True  # one pixel lies on safe-radius boundary x=78
    binary[49:51, 90:92] = True  # outside detected sun
    before = binary.copy()
    disk = {"cx": 50, "cy": 50, "radius": 30}
    out, labels_before, labels_after, removed, safe, _, audit = experiment_ns["combined_conditions"](
        binary, disk, 4, 6, 3, minimum_edge_width=2, edge_radius_fraction=0)
    assert np.array_equal(binary, before)
    assert out.shape == labels_before.shape == labels_after.shape == binary.shape
    assert out.sum() == 10 and labels_after.max() == 2
    assert out[40:42, 40:42].all() and out[45:47, 45:48].all()
    assert not out[49:51, 76:79].any()  # no clipping to rescue the interior portion
    assert audit["components_before"] == 7 and audit["components_removed"] == 5
    assert audit["touching_edge_or_outside"] == 2
    assert np.array_equal(removed, binary & ~out)
    assert np.array_equal(out, labels_after > 0)
    assert not (out & ~safe).any()


def test_eight_connectivity_rejects_diagonally_connected_interior_pixels(experiment_ns):
    binary = np.zeros((21, 21), bool)
    binary[10, 14] = binary[11, 15] = True
    disk = {"cx": 10, "cy": 10, "radius": 6}
    out, _, _, _, _, _, audit = experiment_ns["combined_conditions"](
        binary, disk, 1, 10, 10, minimum_edge_width=1, edge_radius_fraction=0)
    assert audit["components_before"] == 1
    assert not out.any()


def test_empty_masks_and_invalid_conditions(experiment_ns):
    disk = {"cx": 10, "cy": 10, "radius": 8}
    out, _, _, _, _, _, audit = experiment_ns["combined_conditions"](
        np.zeros((21, 21), bool), disk, 1, 10, 10, 1, 0)
    assert not out.any() and audit["components_before"] == audit["components_after"] == 0
    for bounds in [(0, 10, 10), (11, 10, 10), (1.5, 10, 10), (True, 10, 10)]:
        with pytest.raises(ValueError):
            experiment_ns["combined_conditions"](out, disk, *bounds, 1, 0)


def test_removing_false_components_improves_pq_without_erasing_gt(experiment_ns):
    binary = np.zeros((41, 41), bool)
    binary[18:21, 18:21] = True
    binary[3, 3] = True
    gt = [np.indices(binary.shape)[0] < 0]
    gt[0][18:21, 18:21] = True
    _, before, after, _, _, _, _ = experiment_ns["combined_conditions"](
        binary, {"cx": 20, "cy": 20, "radius": 17}, 4, 20, 10, 1, 0)
    row_before = experiment_ns["seg_evaluate"](before, gt)[0]
    row_after = experiment_ns["seg_evaluate"](after, gt)[0]
    assert row_before["instance_fp"] == 1 and row_after["instance_fp"] == 0
    assert row_after["pq"] == row_after["pixel_dice"] == 1
    assert gt[0].sum() == 9
