"""Behavioral checks for the notebook's instance conversion and PQ evaluation."""
from pathlib import Path
import json

import numpy as np
import pytest


@pytest.fixture(scope="module", params=["solar-filament-pre-processing.ipynb",
                                      "solar-filament-all-707-evaluation.ipynb"])
def seg(request):
    path = Path(__file__).resolve().parents[1] / "Final" / request.param
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"]
             if set(c.get("metadata", {}).get("tags", [])) &
             {"segmentation-definitions", "full-eval-definitions"}]
    assert len(cells) == 1
    namespace = {}
    exec("".join(cells[0]["source"]), namespace)
    return namespace


def test_native_geometry_and_eight_connectivity(seg):
    binary = np.zeros((8, 11), bool)
    binary[1, 1] = binary[2, 2] = True  # diagonal neighbors form one instance
    binary[5:7, 8:10] = True
    labels, stats, count = seg["seg_candidates_to_instances"](binary)
    assert count == 2
    assert np.array_equal(labels > 0, binary)
    assert sorted(stats[:, 4]) == [2, 4]
    assert labels[1, 1] == labels[2, 2]


def test_perfect_predictions_and_missed_and_extra_instances(seg):
    labels = np.zeros((8, 12), np.int32)
    labels[1:3, 1:3] = 1
    labels[5:7, 8:10] = 2
    masks = [labels == 1, labels == 2]
    row, _, _, _ = seg["seg_evaluate"](labels, masks)
    assert row["pq"] == row["sq"] == row["rq"] == 1.0
    assert row["pixel_iou"] == row["pixel_dice"] == 1.0
    row, _, _, _ = seg["seg_evaluate"](labels, masks[:1])
    assert (row["instance_tp"], row["instance_fp"], row["instance_fn"]) == (1, 1, 0)
    assert row["pq"] == pytest.approx(2 / 3)
    row, _, _, _ = seg["seg_evaluate"](np.zeros_like(labels), masks)
    assert (row["instance_tp"], row["instance_fp"], row["instance_fn"]) == (0, 0, 2)
    assert row["pq"] == row["pixel_dice"] == 0


def test_strict_threshold_and_no_reused_prediction(seg):
    assert seg["seg_match_instances"](np.array([[0.5]])) == []
    matches = seg["seg_match_instances"](np.array([[0.9], [0.8]]))
    assert matches == [(0, 0, 0.9)]
    # Greedy highest-IoU matching would lose a valid TP in this overlap case.
    matches = seg["seg_match_instances"](np.array([[0.9, 0.6], [0.7, 0.1]]))
    assert {(g, p) for g, p, _ in matches} == {(0, 1), (1, 0)}


def test_empty_cases_are_explicit(seg):
    labels = np.zeros((5, 7), np.int32)
    row, iou, matches, _ = seg["seg_evaluate"](labels, [])
    assert iou.shape == (0, 0) and not matches
    assert row["pq"] == 0 and row["pixel_dice"] == row["pixel_iou"] == 1
    assert np.isnan(row["pixel_precision"])
    with pytest.raises(ValueError, match="nonempty"):
        seg["seg_evaluate"](labels, [np.zeros_like(labels, bool)])
    labels[1:3, 1:3] = 1
    row, _, _, _ = seg["seg_evaluate"](labels, [])
    assert row["instance_fp"] == 1 and row["pixel_dice"] == 0


def test_original_overlapping_and_multipart_instances_are_preserved(seg):
    labels = np.zeros((8, 10), np.int32)
    labels[1:4, 1:4] = 1
    mask = labels > 0
    row, _, matches, _ = seg["seg_evaluate"](labels, [mask, mask.copy()])
    assert len(matches) == 1
    assert row["gt_instances"] == 2 and row["instance_fn"] == 1
    assert row["gt_overlap_pixels"] == 9
    annotation = {"segmentation": [[1, 1, 3, 1, 3, 3, 1, 3], [6, 5, 8, 5, 8, 7, 6, 7]]}
    gt = seg["seg_decode_gt"](annotation, (8, 10))
    labels, _, n = seg["seg_candidates_to_instances"](gt)
    assert n == 2
    row, _, _, _ = seg["seg_evaluate"](labels, [gt])
    assert row["gt_instances"] == 1 and row["pred_instances"] == 2


def test_histogram_iou_matches_independent_coco_rle_computation(seg):
    rng = np.random.default_rng(42)
    binary = rng.random((32, 40)) > 0.88
    labels, _, _ = seg["seg_candidates_to_instances"](binary)
    masks = [rng.random(labels.shape) > 0.75 for _ in range(3)]
    _, actual, _, _ = seg["seg_evaluate"](labels, masks)
    coco = seg["seg_coco_mask"]
    preds = [coco.encode(np.asfortranarray(labels == p, dtype=np.uint8))
             for p in range(1, int(labels.max()) + 1)]
    truths = [coco.encode(np.asfortranarray(m, dtype=np.uint8)) for m in masks]
    expected = np.asarray(coco.iou(preds, truths, [0] * len(truths))).T
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
