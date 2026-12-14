"""Behavioral checks for the new notebook's data, geometry and supervision."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_unet_builder", ROOT / "Final/build_normalized_unet_notebook.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture(scope="module")
def ns():
    return builder.load_namespace()


def test_whole_component_rejection_and_strict_radius(ns):
    mask = np.zeros((100, 100), bool)
    mask[45:49, 45:49] = True  # valid area/span/interior
    mask[49:52, 78:83] = True  # one component reaching the strict safe radius
    mask[60, 50] = True       # undersized
    kept, before, after, removed, safe, band, audit = ns["combined_conditions"](
        mask, {"cx": 50., "cy": 50., "radius": 40.}, 4, 100, 20)
    assert kept.sum() == 16
    assert not kept[49:52, 78:83].any()  # no rescue by clipping its unsafe tail
    assert not safe[50, 82]             # distance exactly R - 8 is excluded
    assert audit["components_before"] == 3
    assert audit["components_after"] == 1


def test_size_bounds_are_inclusive_and_measured_before_rejection(ns):
    mask = np.zeros((100, 100), bool)
    mask[30:32, 30:32] = True   # area 4, span 2: lower area bound
    mask[45:47, 45:49] = True   # area 8, span 4: upper bounds
    mask[60:62, 40:45] = True   # area 10, span 5: reject both
    kept, *_ = ns["combined_conditions"](mask, {"cx": 50., "cy": 50., "radius": 49.}, 4, 8, 4)
    assert kept.sum() == 12


def test_instance_matching_preserves_independent_overlapping_gt(ns):
    truth = np.zeros((32, 32), bool)
    truth[8:16, 8:16] = True
    labels = truth.astype(np.int32)
    score, iou, matches, union = ns["seg_evaluate"](labels, [truth, truth.copy()])
    assert iou.shape == (2, 1)
    assert len(matches) == 1
    assert score["instance_fn"] == 1
    assert score["gt_instances"] == 2
    assert score["pixel_dice"] == 1
    assert score["pq"] == pytest.approx(2/3)


def test_training_sources_and_dates_never_cross_split(ns, tmp_path):
    experiment = ns["AnnotatedTrainExperiment"](
        ROOT / "MAGFilo_1.0_Kaggle_2026", tmp_path / "inventory", smoke=False)
    assert len(experiment.train_records) == 562
    assert len(experiment.val_records) == 145
    assert all(r["source"].startswith("train/train_images/") for r in experiment.records)
    assert not ({r["group"] for r in experiment.train_records} & {r["group"] for r in experiment.val_records})
    assert sum(len(r["image_ids"]) for r in experiment.records) == 1154


@pytest.mark.parametrize("multiview", [False, True])
def test_raw_pipeline_equals_reference_and_targets_stay_unmodified(ns, tmp_path, multiview):
    root = ROOT / "MAGFilo_1.0_Kaggle_2026"
    cached = ns["AnnotatedTrainExperiment"](root, tmp_path / "cached",
        ROOT / "Final/processed_images/solar_preprocessed", smoke=True, multiview=multiview)
    raw = ns["AnnotatedTrainExperiment"](root, tmp_path / "raw", smoke=True, multiview=multiview)
    record = cached.train_records[0]
    cached.prepare_one(record)
    raw.prepare_one(record)
    cv2 = ns["cv2"]
    for key in (["image", "candidate", "clahe"] if multiview else ["image", "candidate"]):
        a = cv2.imread(str(cached.paths(record)[key]), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(str(raw.paths(record)[key]), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(a, b), key
    for view in record["image_ids"]:
        expected = np.zeros((2048, 2048), bool)
        for mask in raw.ground_truth(record, view):
            expected |= mask
        saved = ns["seg_load_binary"](raw.paths(record)["targets"][view], (2048, 2048))
        assert np.array_equal(expected, saved)
    if multiview:
        dataset = ns["AnnotatorDataset"](cached, [record], augment=False)
        assert len(dataset) == 3
        with ns["Image"].open(cached.data / record["source"]) as img:
            original = np.asarray(img.convert("L"))
        inputs = [original] + [cv2.imread(str(cached.paths(record)[key]), cv2.IMREAD_GRAYSCALE)
                               for key in ("clahe", "image")]
        first_target = dataset[0][1]
        for i, expected_input in enumerate(inputs):
            image, target = dataset[i]
            np.testing.assert_array_equal((image[0].numpy() * 255).round(), expected_input)
            assert ns["torch"].equal(target, first_target)
        assert not np.array_equal(inputs[1], inputs[2])
        with pytest.raises(ValueError, match="train-split"):
            ns["AnnotatorDataset"](cached, cached.val_records)
        assert "clahe" not in cached.paths(cached.val_records[0])


def test_network_has_three_encoder_levels_and_receives_no_mask_channel(ns):
    torch = ns["torch"]
    model = ns["ThreeLevelUNet"](8)
    shapes = []
    handles = [m.register_forward_hook(lambda m, i, o: shapes.append(tuple(o.shape[-2:])))
               for m in (model.encoder1, model.encoder2, model.encoder3, model.bottleneck)]
    image = torch.rand(1, 1, 128, 128)
    mask = torch.zeros_like(image)
    mask[:, :, 24:36, 36:80] = 1
    logits = model(image)
    loss = ns["segmentation_loss"](logits, mask, 20.)
    loss.backward()
    assert shapes == [(128, 128), (64, 64), (32, 32), (16, 16)]
    assert logits.shape == image.shape
    assert torch.isfinite(loss)
    assert model.encoder1.layers[0].in_channels == 1
    assert model.encoder1.layers[0].weight.grad.abs().sum() > 0
    for h in handles:
        h.remove()


def make_inference_fixture(ns, tmp_path):
    cv2 = ns["cv2"]
    prepared = tmp_path / "inputs"
    prepared.mkdir()
    records, paths, masks = [], {}, {}
    for index in range(4):
        name = f"fixture_{index}.jpeg"
        record = {"name": name, "source": f"train/train_images/{name}", "split": "train" if index < 2 else "val",
                  "image_ids": [f"view_{index}"], "coco_shape": [32, 32]}
        image = np.full((32, 32), 40, np.uint8)
        image[5+index:12+index, 8:20] = 210
        truth = image > 128
        candidate = truth.copy()
        candidate[5+index, 8:20] = False
        image_path, candidate_path = prepared / f"image_{index}.png", prepared / f"candidate_{index}.png"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(candidate_path), candidate.astype(np.uint8)*255)
        paths[name] = {"image": image_path, "candidate": candidate_path}
        masks[name] = [truth]
        records.append(record)

    def experiment(folder):
        output = tmp_path / folder
        for sub in ("checkpoints", "predictions", "tables"):
            (output / sub).mkdir(parents=True)
        (output / "checkpoints/best.pt").write_bytes(b"same-checkpoint-content")
        return SimpleNamespace(out=output, signature="fixture-v1", records=records, smoke=True,
                paths=lambda r: paths[r["name"]], ground_truth=lambda r, v: masks[r["name"]])

    class CountingModel(ns["torch"].nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, image):
            self.calls += 1
            return image*8 - 4

    return experiment, CountingModel


def test_parallel_inference_matches_serial_and_uses_concurrent_workers(ns, tmp_path, monkeypatch):
    import threading
    make_experiment, Model = make_inference_fixture(ns, tmp_path)
    serial, parallel = make_experiment("serial"), make_experiment("parallel")
    device = ns["torch"].device("cpu")
    expected, _, _ = ns["compare_predictions"](Model(), serial, device, batch_size=1, workers=1, loader_workers=1)
    original = ns["_score_inference_record"]
    barrier = threading.Barrier(2)
    threads = set()

    def score(*args):
        threads.add(threading.get_ident())
        barrier.wait(timeout=10)  # Two scoring tasks must actually run together.
        return original(*args)

    monkeypatch.setitem(ns, "_score_inference_record", score)
    actual, _, _ = ns["compare_predictions"](Model(), parallel, device, batch_size=2, workers=2, loader_workers=2)
    ns["pd"].testing.assert_frame_equal(expected, actual)
    assert len(threads) == 2
    for record in serial.records:
        stem = Path(record["name"]).stem
        for suffix in ("_unet.png", "_probability.png"):
            a = ns["cv2"].imread(str(serial.out / "predictions" / (stem + suffix)), -1)
            b = ns["cv2"].imread(str(parallel.out / "predictions" / (stem + suffix)), -1)
            assert np.array_equal(a, b)


def test_epoch_validation_scores_concurrently_with_identical_results(ns, tmp_path, monkeypatch):
    import threading
    make_experiment, Model = make_inference_fixture(ns, tmp_path)
    exp, model = make_experiment("validation"), Model()
    exp.val_records = exp.records
    exp.threshold, exp.min_area = .55, 3
    # Make the final record have two annotators, including an overlapping instance.
    exp.records[-1]["image_ids"].append("extra")
    original_gt = exp.ground_truth
    exp.ground_truth = lambda r, v: original_gt(r, v) * (2 if v == "extra" else 1)
    cfg = {"positive_weight": 5., "dice_weight": .7}
    device = ns["torch"].device("cpu")
    serial = ns["validate_model"](model, exp, device, False, {**cfg, "validation_workers": 1})
    score = ns["_score_validation_image"]
    threads, owner = set(), threading.get_ident()
    barrier = threading.Barrier(2)

    def concurrent_score(*args):
        threads.add(threading.get_ident())
        barrier.wait(timeout=10)
        return score(*args)

    monkeypatch.setitem(ns, "_score_validation_image", concurrent_score)
    parallel = ns["validate_model"](model, exp, device, False, {**cfg, "validation_workers": 2})
    assert serial == parallel and len(threads) == 2 and owner not in threads
    assert ns["model_signature"](exp, cfg) == ns["model_signature"](exp, {**cfg, "validation_workers": 2})
    assert ns["IMPLEMENTATION_SHA256"] == builder.SERIAL_V2_IMPLEMENTATION_SHA256

    def broken_score(*args):
        raise ValueError("invalid GT")
    monkeypatch.setitem(ns, "_score_validation_image", broken_score)
    with pytest.raises(ValueError, match="invalid GT"):
        ns["validate_model"](model, exp, device, False, {**cfg, "validation_workers": 2})


def test_parallel_prediction_cache_avoids_model_and_invalidates_on_checkpoint_change(ns, tmp_path):
    import json
    make_experiment, Model = make_inference_fixture(ns, tmp_path)
    experiment, model = make_experiment("cache"), Model()
    device = ns["torch"].device("cpu")
    ns["compare_predictions"](model, experiment, device, workers=2)
    assert model.calls == 2
    model.calls = 0
    ns["compare_predictions"](model, experiment, device, workers=2)
    assert model.calls == 0
    profile = json.loads((experiment.out / "tables/inference_profile.json").read_text())
    assert profile["cached_images"] == 4 and profile["inferred_images"] == 0
    (experiment.out / "checkpoints/best.pt").write_bytes(b"changed-checkpoint-content")
    ns["compare_predictions"](model, experiment, device, workers=2)
    assert model.calls == 2


def test_parallel_worker_failure_is_not_reported_as_success(ns, tmp_path):
    make_experiment, Model = make_inference_fixture(ns, tmp_path)
    experiment = make_experiment("failure")
    experiment.paths(experiment.records[0])["candidate"].write_bytes(b"invalid-png")
    with pytest.raises(ValueError, match="native mask"):
        ns["compare_predictions"](Model(), experiment, ns["torch"].device("cpu"), workers=2)
    assert not (experiment.out / "comparison_complete.json").exists()


def test_tuning_companion_retains_original_split_fingerprint(ns, tmp_path):
    root = ROOT / "MAGFilo_1.0_Kaggle_2026"
    legacy = ns["AnnotatedTrainExperiment"](root, tmp_path / "original")
    expanded = ns["AnnotatedTrainExperiment"](root, tmp_path / "expanded", multiview=True)
    assert legacy.signature == "ee4574cb229a8b46ec8bf7fc84a98f44df76f1bf2643386abb132c8e489267fc"
    assert expanded.signature != legacy.signature
    assert expanded.records == legacy.records
    assert len(ns["AnnotatorDataset"](expanded, expanded.train_records)) == 1686
    with pytest.raises(ValueError, match="different experiment"):
        ns["AnnotatedTrainExperiment"](root, tmp_path / "original", multiview=True)


def test_inference_batch_halves_after_out_of_memory(ns):
    torch = ns["torch"]

    class MemoryLimitedModel(torch.nn.Module):
        def forward(self, images):
            if len(images) > 1:
                raise torch.cuda.OutOfMemoryError("simulated batch memory limit")
            return images * 8 - 4

    loaded = [({}, np.full((32, 32), value, np.uint8), None) for value in (20, 200)]
    profile = {"network_forward_seconds": 0., "forward_batches": 0,
               "effective_batch_size": 2, "oom_retries": 0}
    probabilities = ns["_forward_inference_batch"](MemoryLimitedModel(), loaded, torch.device("cpu"), False, profile)
    assert profile["effective_batch_size"] == 1
    assert profile["oom_retries"] == 1 and profile["forward_batches"] == 2
    assert len(probabilities) == 2
    assert probabilities[0].max() < .5 < probabilities[1].min()


def test_notebook_upgrade_preserves_workers_and_notes_and_clears_old_results(tmp_path, monkeypatch):
    import nbformat
    path = tmp_path / "user_notebook.ipynb"
    settings = nbformat.v4.new_code_cell(
        'import os\nMODE = "full"\nEPOCHS = 20\nWORKERS = 6', metadata={"tags": ["settings"]})
    trained = nbformat.v4.new_code_cell('existing_model = True', execution_count=7,
        metadata={"tags": ["training"]},
        outputs=[nbformat.v4.new_output("stream", name="stdout", text="Existing completed training\n")])
    original = nbformat.v4.new_notebook(cells=[settings, trained, nbformat.v4.new_markdown_cell("My experiment notes")])
    nbformat.write(original, path)
    monkeypatch.setattr(builder, "NOTEBOOK_PATH", path)
    builder.build()
    result = nbformat.read(path, as_version=4)
    assert 'os.environ.get("FILAMENT_UNET_MODE", "smoke")' in result.cells[0].source
    assert 'LEARNING_RATE = 1e-4' in result.cells[0].source
    assert 'WORKERS = 6' in result.cells[0].source
    assert 'INFERENCE_BATCH_SIZE = 2' in result.cells[0].source
    assert result.cells[1].execution_count is None and not result.cells[1].outputs
    assert result.cells[2].source == "My experiment notes"
