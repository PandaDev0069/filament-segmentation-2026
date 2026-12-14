"""Behavioral checks for structural supervision, instance decoding and isolation."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("structure_builder", ROOT / "Final/build_structure_experiments_notebook.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture(scope="module")
def ns():
    return builder.load_namespace()


def test_crop_rasterization_preserves_original_annotation(ns):
    import json
    data = json.loads((ROOT / "MAGFilo_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json").read_text())
    for a in data["annotations"][::811]:
        box, crop = ns["annotation_crop"](a)
        original = ns["seg_decode_gt"](a, (2048, 2048))
        assert int(crop.sum()) == int(original.sum())
        np.testing.assert_array_equal(crop, original[box])


def test_topology_loss_detects_a_broken_structure(ns):
    torch = ns["torch"]
    truth = torch.zeros(1, 1, 48, 64)
    truth[..., 20:25, 5:59] = 1
    good = truth*.98+.01
    bad = good.clone(); bad[..., 28:36] = .01
    assert ns["cldice_loss"](good, truth) < ns["cldice_loss"](bad, truth)
    bad.requires_grad_()
    loss = ns["cldice_loss"](bad, truth); loss.backward()
    assert torch.isfinite(bad.grad).all() and bad.grad.abs().sum() > 0


def test_affinity_separates_touching_instances_without_erasing_pixels(ns):
    mask = np.zeros((40, 50), bool); mask[10:30, 5:45] = True
    affinity = np.ones((4, 40, 50), np.float32)
    affinity[0, :, 24] = 0
    affinity[1, :, 25] = 0
    affinity[3, :, 24] = 0
    labels = ns["affinity_instances"](mask, affinity)
    assert labels.max() == 2
    assert np.array_equal(labels > 0, mask)
    assert labels[20, 10] != labels[20, 40]


def test_reconnection_requires_spine_and_probability_evidence(ns):
    labels = np.zeros((64, 80), np.int32)
    labels[29:34, 8:34] = 1; labels[29:34, 40:68] = 2
    p = (labels > 0).astype(np.float32)*.9
    spine = p.copy()
    affinity = np.ones((4, 32, 40), np.float32)
    unchanged, audit = ns["reconnect_instances"](labels.copy(), p, spine, affinity)
    assert unchanged.max() == 2 and audit["accepted"] == 0
    p[29:34, 33:41] = .5; spine[29:34, 33:41] = .8
    joined, audit = ns["reconnect_instances"](labels.copy(), p, spine, affinity)
    assert joined.max() == 1 and audit["accepted"] == 1
    labels[20:43, 36:39] = 3
    _, audit = ns["reconnect_instances"](labels.copy(), p, spine, affinity)
    assert audit["accepted"] == 0


def test_all_arms_share_initialization_and_disabled_heads_have_no_gradient(ns):
    torch = ns["torch"]
    ns["seed_everything"](42); one = ns["StructureUNet"](8)
    ns["seed_everything"](42); two = ns["StructureUNet"](8)
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), two.parameters()))
    ids = torch.zeros(1, 64, 64, dtype=torch.int32); ids[:, 20:25, 5:59] = 1
    outputs = one(torch.rand(1, 1, 64, 64))
    loss, _ = ns["structure_loss"](outputs, ids, (ids[:, None] > 0).float(), ns["ARMS"]["E1_mask"], 0)
    loss.backward()
    assert one.head.weight.grad.abs().sum() > 0
    assert one.spine_head.weight.grad is None and one.affinity_head.weight.grad is None


def test_partitions_and_candidate_calibration_are_date_disjoint(ns, tmp_path):
    settings = {"mode": "full", "epochs": 1, "seed": 42, "base_channels": 8,
                "learning_rate": 1e-3, "accumulation": 4, "workers": 1, "threshold": .55, "min_area": 350}
    study = ns["StructureStudy"](ROOT / "MAGFilo_1.0_Kaggle_2026", tmp_path / "study", settings,
                                 ROOT / "Final/processed_images/normalized_unet_multiview_full")
    dates = [{r["group"] for r in records} for records in (study.fit, study.calibration, study.evaluation)]
    assert all(not dates[i] & dates[j] for i in range(3) for j in range(i+1, 3))
    assert len(study.fit)+len(study.calibration) == 562 and len(study.evaluation) == 145


def test_threaded_loading_preserves_order_and_values(ns):
    torch = ns["torch"]
    class Data:
        def __len__(self):
            return 17
        def __getitem__(self, index):
            return (torch.tensor([index]), torch.tensor(index*2), torch.tensor([index+3]))
    one = list(ns["threaded_structure_batches"](Data(), 42, 1))
    eight = list(ns["threaded_structure_batches"](Data(), 42, 8))
    assert len(one) == 17
    assert all(torch.equal(a, b) for row1, row2 in zip(one, eight) for a, b in zip(row1, row2))


def test_threaded_inference_encoding_preserves_exact_probabilities(ns, tmp_path):
    from types import SimpleNamespace
    torch, cv2 = ns["torch"], ns["cv2"]
    root = tmp_path / "models/E1_mask"; root.mkdir(parents=True)
    (root / "last.pt").write_bytes(b"test checkpoint")
    image = np.arange(64*64, dtype=np.uint16).reshape(64, 64).astype(np.uint8)
    image_path = tmp_path / "input.png"; cv2.imwrite(str(image_path), image)
    class Model(torch.nn.Module):
        def forward(self, x):
            return {"mask": x*3-1, "spine": x*2-2, "affinity": x[..., ::2, ::2].repeat(1, 4, 1, 1)}
    records = [{"name": f"image_{i}.jpeg"} for i in range(9)]
    study = SimpleNamespace(out=tmp_path, settings={"workers": 8}, calibration=records[:4],
                            evaluation=records[4:], input_path=lambda r: image_path)
    ns["infer_structure_arm"](study, "E1_mask", Model(), torch.device("cpu"))
    expected = np.rint(torch.sigmoid(torch.from_numpy(image).float()/255*3-1).numpy()*65535).astype(np.uint16)
    for r in records:
        with np.load(tmp_path / "predictions/E1_mask" / (Path(r["name"]).stem+".npz")) as z:
            np.testing.assert_array_equal(z["mask"][0], expected)


def test_shared_threshold_uses_only_calibration_and_handles_underconfidence(ns, tmp_path, monkeypatch):
    from types import SimpleNamespace
    for folder in ("models/E1_mask", "postprocessing", "tables"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "models/E1_mask/last.pt").write_bytes(b"calibration checkpoint")
    truth = np.zeros((32, 32), bool); truth[10:15, 5:25] = True
    probability = np.where(truth, .46, .01).astype(np.float32)[None]
    records = [{"name": "calibration.jpeg", "group": "20110101", "image_ids": ["annotator"]}]
    def ground_truth(record, view):
        assert record["name"] == "calibration.jpeg"
        return [truth]
    study = SimpleNamespace(out=tmp_path, signature="frozen_training", calibration=records,
            settings={"workers": 2, "min_area": 1, "mode": "full"},
            base=SimpleNamespace(ground_truth=ground_truth))
    monkeypatch.setitem(ns, "load_structure_prediction", lambda s, arm, record: {"mask": probability})
    monkeypatch.setitem(ns, "STRUCTURE_ACTIVE_LOG", None)
    threshold, sweep = ns["calibrate_shared_mask_threshold"](study)
    assert threshold == .45
    assert sweep.loc[sweep.threshold.eq(.55), "pq"].iloc[0] == 0
    assert sweep.loc[sweep.threshold.eq(.45), "pq"].iloc[0] == 1
