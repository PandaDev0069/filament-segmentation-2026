"""Checks for U-Net post-processing, the false-detection filter and their scoring."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("upf", ROOT / "Final/unet_postprocess_filter.py")
upf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upf)

H, W = upf.IMAGE_SHAPE
PREPARED = ROOT / "Final/processed_images/normalized_unet_multiview_full"
ANNOTATIONS = ROOT / "MAGFilo_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"


def flat_box(y0, y1, x0, x1):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return np.flatnonzero(mask)


class SyntheticData:
    """Stands in for FilamentData with in-memory images."""

    def __init__(self, items):
        self.items = {item["record"]["name"]: item for item in items}

    def truth(self, record):
        return self.items[record["name"]]["truth"]

    def image(self, record):
        return self.items[record["name"]]["image"]

    def candidate(self, record):
        return self.items[record["name"]]["candidate"]

    def disk(self, record):
        return (W / 2, H / 2, 900.0)


def test_grouping_joins_close_pieces_without_changing_pixels():
    mask = np.zeros((H, W), np.uint8)
    mask[100:110, 100:200] = 1
    mask[100:110, 206:300] = 1  # gap of 6 px
    mask[500:510, 500:600] = 1
    for merge, expected in ((0, 3), (2, 3), (4, 2)):
        labels, n, pieces = upf.group_components(mask, merge)
        assert n == expected and labels.max() == n
        np.testing.assert_array_equal(labels > 0, mask > 0)
        assert pieces.sum() == 3
    labels, n, pieces = upf.group_components(mask, 4)
    assert labels[105, 150] == labels[105, 250] != labels[505, 550]
    assert sorted(pieces.tolist()) == [1, 2]


def test_scores_match_reference_definition():
    labels = np.zeros((H, W), np.int32)
    labels[100:110, 100:200] = 1  # matches GT 0 with IoU 1
    labels[300:310, 100:160] = 2  # overlaps GT 1 at IoU 0.6
    labels[600:610, 600:700] = 3  # false positive
    truth = {"a": [flat_box(100, 110, 100, 200), flat_box(300, 310, 100, 200), flat_box(900, 910, 0, 50)]}
    (row,) = upf.score_labels(labels, 3, truth)
    assert (row["instance_tp"], row["instance_fp"], row["instance_fn"]) == (2, 1, 1)
    assert row["sq"] == pytest.approx(0.8)
    assert row["rq"] == pytest.approx(2 / 3)
    assert row["pq"] == pytest.approx(row["sq"] * row["rq"])
    np.testing.assert_allclose(
        upf.component_matches(labels.ravel(), 3, truth["a"]), [1.0, 0.6, 0.0]
    )
    component_iou, gt_matched = upf.match_flags(labels.ravel(), 3, truth["a"])
    np.testing.assert_allclose(component_iou, [1.0, 0.6, 0.0])
    assert gt_matched.tolist() == [True, True, False]


def test_features_describe_a_dark_elongated_bar():
    labels = np.zeros((H, W), np.int32)
    labels[1000:1010, 900:1100] = 1
    image = np.full((H, W), 150, np.uint8)
    image[labels > 0] = 60
    probability = np.where(labels > 0, 0.9, 0.0).astype(np.float32)
    candidate = np.zeros((H, W), bool)
    candidate[1000:1010, 900:1000] = True
    table = upf.component_features(
        labels, 1, np.array([1]), probability, image, upf.local_background(image),
        candidate, (W / 2, H / 2, 900.0),
    )
    row = table.iloc[0]
    assert np.exp(row.log_area) == pytest.approx(2000)
    assert (row.bbox_width, row.bbox_height) == (200, 10)
    assert row.elongation > 10
    assert row.contrast > 0
    assert row.candidate_fraction == pytest.approx(0.5)
    assert row.prob_mean == pytest.approx(0.9)
    assert row.radial_centroid < 0.05
    assert list(table.columns) == list(upf.FEATURES)


def make_synthetic(count, seed):
    """Dark bars are annotated filaments; bright blobs are unannotated false detections."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(count):
        image = np.full((H, W), 150, np.uint8)
        probability = np.zeros((H, W), np.float32)
        truth = []
        for j in range(3):
            y, x = 300 + 400 * j, int(rng.integers(300, 1500))
            image[y : y + 12, x : x + 250] = 70
            probability[y : y + 12, x : x + 250] = 0.9
            truth.append(flat_box(y, y + 12, x, x + 250))
        for j in range(3):
            y, x = 400 + 400 * j, int(rng.integers(300, 1500))
            probability[y : y + 30, x : x + 30] = 0.9  # compact, not darker than surroundings
        items.append(
            {
                "record": {"name": f"img{i}", "group": f"day{i % 6}"},
                "image": image,
                "probability": probability,
                "candidate": np.zeros((H, W), bool),
                "truth": {"a": truth},
            }
        )
    return items


def test_fast_grid_equals_exact_scoring():
    items = make_synthetic(3, seed=1)
    data = SyntheticData(items)
    tables, counts = [], {}
    for item in items:
        table, truth_counts = upf.image_component_tables(
            data, item["record"], item["probability"], (0.5,), (0, 10)
        )
        tables.append(table)
        counts[item["record"]["name"]] = truth_counts
    grid = upf.fast_grid(pd.concat(tables, ignore_index=True), counts, (20, 1000))
    for row in grid.itertuples():
        exact = []
        for item in items:
            labels, n = upf.predict_instances(
                data, item["record"], item["probability"], row.threshold, row.merge, row.min_area
            )
            exact.append(upf.score_labels(labels, n, item["truth"])[0])
        assert row.pq == pytest.approx(np.mean([e["pq"] for e in exact]))
        assert row.sq == pytest.approx(np.mean([e["sq"] for e in exact]))
        assert row.rq == pytest.approx(np.mean([e["rq"] for e in exact]))


def test_filter_learns_to_drop_false_detections():
    items = make_synthetic(30, seed=2)
    data = SyntheticData(items)
    tables, counts = [], {}
    for item in items:
        table, truth_counts = upf.image_component_tables(
            data, item["record"], item["probability"], (0.5,), (0,)
        )
        tables.append(table)
        counts[item["record"]["name"]] = truth_counts
    result = upf.tune(
        pd.concat(tables, ignore_index=True), counts, (20,), np.arange(0, 1, 0.1),
        top_settings=1, log=lambda message: None,
    )
    assert result["post"]["pq"] == pytest.approx(2 / 3)  # 3 exact matches, 3 false positives
    assert result["filter"]["pq"] == pytest.approx(1.0)
    held_out = make_synthetic(1, seed=3)[0]
    labels, n = upf.predict_instances(
        SyntheticData([held_out]), held_out["record"], held_out["probability"], 0.5, 0, 20,
        result["model"], result["filter"]["keep_cutoff"],
    )
    assert upf.score_labels(labels, n, held_out["truth"])[0]["pq"] == pytest.approx(1.0)


@pytest.mark.skipif(not (PREPARED / "predictions").is_dir(), reason="needs the prepared run")
def test_reference_scores_reproduced_on_real_predictions():
    data = upf.FilamentData(PREPARED, ANNOTATIONS)
    reference = pd.read_csv(PREPARED / "tables/metrics_per_annotator.csv")
    reference = reference[reference.method == "U-Net output"].set_index(["image", "annotator"])
    for record in data.split("val")[:3]:
        probability = upf.read_probability(
            PREPARED / "predictions" / f"{data.stem(record)}_probability.png"
        )
        labels, n = upf.predict_instances(data, record, probability, 0.55, 0, 350)
        for row in upf.score_labels(labels, n, data.truth(record)):
            expected = reference.loc[(record["name"], row["annotator"])]
            for key in ("pq", "sq", "rq", "pixel_dice"):
                assert row[key] == pytest.approx(expected[key], abs=1e-9)


def test_unet_copy_matches_the_ablation_notebook_model():
    import json
    import torch

    notebook = json.loads((ROOT / "Final/solar-filament-unet-one-channel-ablation.ipynb").read_text(encoding="utf-8"))
    namespace = {"__name__": "ablation"}
    exec(compile("".join(notebook["cells"][3]["source"]), "ablation_cell3", "exec"), namespace)
    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 64)
    for width, signed in ((4, True), (8, False)):
        reference = namespace["ThreeLevelUNet"](width, signed_head=signed).eval()
        copy = upf.build_unet(width, signed).eval()
        copy.load_state_dict(reference.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(copy(x), reference(x), rtol=0, atol=0)


def test_overlay_colours_match_status():
    image = np.full((H, W), 100, np.uint8)
    labels = np.zeros((H, W), np.int32)
    labels[100:110, 100:200] = 1  # matches the first filament
    labels[300:310, 100:200] = 2  # false detection
    removed = np.zeros((H, W), bool)
    removed[500:510, 100:200] = True
    truth = [flat_box(100, 110, 100, 200), flat_box(700, 720, 100, 200)]  # second is missed
    rgb = upf.overlay(image, labels, 2, truth, (0, 0, 1024), removed=removed)
    assert rgb.shape == (1024, 1024, 3)
    green, red, gray = rgb[105, 150], rgb[305, 150], rgb[505, 150]
    assert green[1] > green[0] and green[1] > green[2]
    assert red[0] > red[1] and red[0] > red[2]
    assert abs(int(gray[0]) - int(gray[2])) < 40 and gray[2] > 80
    assert tuple(rgb[700, 150]) == upf.STATUS_COLORS["missed"]  # outline of the missed filament
    assert tuple(rgb[97, 150]) == upf.STATUS_COLORS["matched"]  # box above the matched instance
    weight = np.zeros((H, W))
    weight[1500:1600, 1700:1800] = 1
    y, x = upf.busiest_window(weight, 512)
    assert y <= 1500 and y + 512 >= 1600 and x <= 1700 and x + 512 >= 1800
