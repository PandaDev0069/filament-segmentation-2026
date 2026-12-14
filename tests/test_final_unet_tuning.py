"""Validate optimized scoring, weighting and selection against frozen semantics."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Final"))
spec = importlib.util.spec_from_file_location("tuned_builder", ROOT / "Final/build_tuned_unet_notebook.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture(scope="module")
def ns():
    return builder.load_namespace()


@pytest.mark.parametrize("min_area", [0, 4, 12, 10000])
def test_sparse_scoring_matches_reference_with_overlapping_gt(ns, min_area):
    cv2 = ns["cv2"]
    prediction = np.zeros((48, 48), np.uint8)
    prediction[6:18, 8:20] = 1
    prediction[30:33, 30:33] = 1
    prediction[40, 40] = 1
    truth = prediction.astype(bool)
    overlap = np.zeros_like(truth)
    overlap[8:20, 9:21] = True
    masks = [truth, overlap, overlap.copy()]
    _, labels = cv2.connectedComponents(prediction, connectivity=8)
    sparse = ns["sparse_ground_truth"](masks, prediction.shape)
    actual = ns["score_sparse_labels"](labels, sparse, min_area)
    areas = np.bincount(labels.ravel())
    keep = (areas >= min_area) & (np.arange(len(areas)) > 0)
    _, cleaned = cv2.connectedComponents(keep[labels].astype(np.uint8), connectivity=8)
    expected, *_ = ns["seg_evaluate"](cleaned, masks)
    for metric, value in actual.items():
        if np.isnan(value):
            assert np.isnan(expected[metric])
        else:
            assert value == pytest.approx(expected[metric], abs=1e-12), metric
    assert np.array_equal(masks[0], truth)  # GT was never filtered.


def test_strict_iou_cutoff_and_one_to_one_matching(ns):
    labels = np.zeros((8, 8), np.int32)
    labels[2:4, 2:6] = 1
    gt = np.zeros_like(labels, bool)
    gt[2:4, 2:4] = True
    score = ns["score_sparse_labels"](labels, ns["sparse_ground_truth"]([gt], gt.shape))
    assert score["instance_tp"] == 0  # IoU exactly 0.5 is not a valid match.


def test_image_balanced_means_and_checkpoint_objective(ns):
    rows = []
    for image, values in (("A", [.2, .4, .6]), ("B", [.8])):
        for view, value in enumerate(values):
            rows.append({"image": image, "annotator": view, "threshold": .5, "min_area": 0,
                         **{metric: value for metric in ns["SCORE_COLUMNS"]}})
    _, _, summary = ns["summarize_tuning_rows"](rows)
    assert summary.iloc[0].pq == pytest.approx(.6)
    assert summary.iloc[0].images == 2
    candidates = ns["pd"].DataFrame([
        {"name": "dice", "pq": .1, "pixel_dice": .9},
        {"name": "pq", "pq": .3, "pixel_dice": .5}])
    assert ns["rank_tuning"](candidates).iloc[0]["name"] == "pq"
    assert ns["rank_tuning"](candidates, "pixel_dice").iloc[0]["name"] == "dice"


def test_configurable_loss_is_baseline_equivalent_and_has_finite_gradients(ns):
    torch = ns["torch"]
    logits = torch.randn(2, 1, 24, 24, requires_grad=True)
    target = (torch.rand_like(logits) > .95).float()
    actual = ns["tuning_loss"](logits, target, 20., .5)
    expected = ns["segmentation_loss"](logits, target, 20.)
    assert actual.item() == pytest.approx(expected.item())
    ns["tuning_loss"](logits, target, 5., .7).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_baseline_directory_cannot_be_used_for_output(ns, tmp_path):
    with pytest.raises(ValueError, match="outside the baseline"):
        ns["prepare_tuning"](tmp_path, tmp_path / "baseline", tmp_path / "baseline/tuning")


def test_standalone_notebook_compiles_and_keeps_no_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "NOTEBOOK_PATH", tmp_path / "tuning.ipynb")
    path = builder.build()
    notebook = builder.nbformat.read(path, as_version=4)
    builder.nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, "tuning_cell", "exec")
            assert cell.execution_count is None and not cell.outputs
    embedded = next(c.source for c in notebook.cells if "embedded-implementation" in c.metadata.get("tags", []))
    assert "from build_normalized_unet_notebook" not in embedded
    settings = next(c.source for c in notebook.cells if "settings" in c.metadata.get("tags", []))
    assert 'os.environ.get("FILAMENT_TUNE_MODE", "smoke")' in settings


def test_original_checkpoint_remains_selected_when_trials_regress(ns, tmp_path, monkeypatch):
    from types import SimpleNamespace
    torch = ns["torch"]
    baseline = tmp_path / "baseline"
    (baseline / "checkpoints").mkdir(parents=True)
    checkpoint = {"model": {"weight": torch.tensor([7.])}, "base_channels": 8, "epoch": 9}
    torch.save(checkpoint, baseline / "checkpoints/best.pt")
    output = tmp_path / "tuning"
    output.mkdir()
    ctx = SimpleNamespace(out=output, baseline=baseline, checkpoint=checkpoint,
        checkpoint_hash="baseline-hash", signature="search", objective="pq",
        plan={"trials": [{"name": "regressed"}], "pilot_epochs": 1,
              "finalist_epochs": 3, "finalists": 1})
    monkeypatch.setitem(ns, "tuning_model", lambda ctx: None)
    monkeypatch.setitem(ns, "evaluate_tuning", lambda *a: ns["pd"].DataFrame([
        {"pq": .2, "pixel_dice": .6, "threshold": .5, "min_area": 0}]))
    monkeypatch.setitem(ns, "train_tuning_trial", lambda *a: {
        "name": "regressed", "epoch": 1, "pq": .1, "pixel_dice": .65,
        "checkpoint": "unused.pt"})
    leaderboard = ns["run_tuning_search"](ctx)
    assert leaderboard.iloc[0]["name"] == "baseline"
    selected = torch.load(output / "selected_raw.pt", weights_only=True)
    assert selected["source_name"] == "baseline"
    assert torch.equal(selected["model"]["weight"], checkpoint["model"]["weight"])


def test_exported_prediction_removes_whole_small_components_without_gt(ns):
    torch = ns["torch"]

    class IdentityLogits(torch.nn.Module):
        def forward(self, image):
            return image * 20 - 10

    image = np.zeros((32, 32), np.uint8)
    image[4:12, 4:12] = 255
    image[20:22, 20:22] = 255
    probability, prediction = ns["predict_tuned"](
        IdentityLogits(), image, .5, 8, torch.device("cpu"))
    assert prediction.sum() == 64
    assert prediction[4:12, 4:12].all() and not prediction[20:22, 20:22].any()
    assert probability[20:22, 20:22].min() > .5
