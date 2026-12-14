"""Implementation embedded by build_normalized_unet_notebook.py.

The notebook also embeds the exact filtering and scoring functions extracted from
the two reference notebooks. This file deliberately does not import those files
or execute either notebook.
"""

import os
import re
import sys
import time
import random
import math
import copy
import json
import hashlib
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display, Markdown
from pycocotools import mask as seg_coco_mask
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def payload_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_dataset(override=None):
    if override:
        candidates = [Path(override)]
    else:
        here = Path.cwd().resolve()
        candidates = [p for b in (here, *here.parents)
                      for p in (b, b / "MAGFilo_1.0_Kaggle_2026")]
        if Path("/kaggle/input").is_dir():
            candidates += [p.parent.parent for p in Path("/kaggle/input").rglob(ANNOTATION_NAME)]
    found = next((p.resolve() for p in candidates if (p / "train" / ANNOTATION_NAME).is_file()), None)
    if found is None:
        raise FileNotFoundError("Set DATASET_OVERRIDE to the directory containing train/.")
    return found


def discover_reference_cache(data_root, override=None):
    if override:
        paths = [Path(override)]
    else:
        here = Path.cwd().resolve()
        paths = [data_root.parent / "Final/processed_images/solar_preprocessed"]
        paths += [b / "processed_images/solar_preprocessed" for b in (here, *here.parents)]
        paths += [b / "Final/processed_images/solar_preprocessed" for b in (here, *here.parents)]
    return next((p.resolve() for p in paths if (p / "preprocessing_config.json").is_file()), None)


class AnnotatedTrainExperiment:
    """Read only annotated images under train; no discovery or access to test/."""

    def __init__(self, data_root, output_root, reference_cache=None, smoke=False, multiview=False):
        self.data = Path(data_root).resolve()
        self.out = Path(output_root).resolve()
        self.reference = Path(reference_cache).resolve() if reference_cache else None
        self.smoke = bool(smoke)
        self.multiview = multiview
        self.threshold, self.min_area = (.55, 350) if multiview else (.5, 0)
        existing = self.out / "experiment.json"
        if existing.exists():
            previous = json.loads(existing.read_text(encoding="utf-8"))
            if previous.get("multiview", False) != multiview or previous["smoke"] != self.smoke:
                raise ValueError("Output directory already belongs to a different experiment or mode.")
        self.annotation_path = self.data / "train" / ANNOTATION_NAME
        self.annotation_hash = seg_sha256(self.annotation_path)
        if self.annotation_hash != FILTER_CONFIG["annotation_area_filter"]["annotation_sha256"]:
            raise ValueError("Annotation file differs from the one used to select the reference conditions.")
        self.cfg = copy.deepcopy(FILTER_CONFIG)
        self.coco = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        self.images = {v["id"]: v for v in self.coco["images"]}
        if len(self.images) != len(self.coco["images"]):
            raise ValueError("Duplicate annotation image IDs.")
        self.annotations = defaultdict(list)
        for ann in self.coco["annotations"]:
            if ann["image_id"] not in self.images or ann.get("iscrowd", 0):
                raise ValueError("Unexpected orphan or crowd annotation.")
            self.annotations[ann["image_id"]].append(ann)
        rows_by_name = defaultdict(list)
        for row in self.images.values():
            if Path(row["file_name"]).name != row["file_name"]:
                raise ValueError("Expected plain training image filenames in these annotations.")
            rows_by_name[row["file_name"]].append(row)
        train_root = (self.data / "train").resolve()
        records = []
        for name, views in sorted(rows_by_name.items()):
            path = (train_root / "train_images" / name).resolve()
            if not path.is_relative_to(train_root) or not path.is_file():
                raise FileNotFoundError(f"Annotated image missing from train/train_images: {name}")
            shapes = {(int(v["height"]), int(v["width"])) for v in views}
            if shapes != {(2048, 2048)}:
                raise ValueError(f"Expected native 2048 x 2048 annotations: {name}")
            match = re.match(r"(\d{8})", name)
            if not match:
                raise ValueError(f"Cannot group observation dates: {name}")
            if not any(self.annotations[v["id"]] for v in views):
                raise ValueError(f"No annotations for {name}")
            records.append({"source": path.relative_to(self.data).as_posix(), "name": name,
                            "output_name": path.stem + ".png", "source_split": "train",
                            "group": match.group(1), "image_ids": sorted(v["id"] for v in views),
                            "coco_shape": [2048, 2048]})
        # Reproduce the reference date-group split using annotated TRAIN images only.
        groups = sorted({r["group"] for r in records})
        shuffled = np.random.default_rng(42).permutation(groups)
        val_groups = set(shuffled[:max(1, min(len(groups) - 1, round(len(groups) * .20)))])
        for r in records:
            r["split"] = "val" if r["group"] in val_groups else "train"
        if len(records) != 707 or len(self.images) != 1154:
            raise ValueError("The frozen filter experiment expects 707 images / 1,154 annotator views.")
        self.reference_postfilter = None
        if self.reference:
            manifest = json.loads((self.reference / "split_manifest.json").read_text(encoding="utf-8"))
            expected = {r["source"]: r for r in manifest["records"] if r["source_split"] == "train"}
            if set(expected) != {r["source"] for r in records}:
                raise ValueError("Reference split does not cover the same annotated training sources.")
            for r in records:
                old = expected[r["source"]]
                if (old["split"] != r["split"] or set(old["image_ids"]) != set(r["image_ids"])):
                    raise ValueError("Training/validation split differs from the frozen filter experiment.")
            baseline = json.loads((self.reference / "preprocessing_config.json").read_text(encoding="utf-8"))
            if baseline["annotation_sha256"] != self.annotation_hash:
                raise ValueError("Reference cache annotation hash mismatch.")
            for key, value in baseline["parameters"].items():
                if key.startswith(("hough_", "disk_", "radial_", "polynomial_")) or key == "median_kernel":
                    if value != self.cfg[key]:
                        raise ValueError(f"Reference float-stage parameter mismatch: {key}")
            self.reference_baseline = baseline
            post = self.reference / "postfilter_all_707"
            if (post / "experiment_config.json").is_file():
                previous = json.loads((post / "experiment_config.json").read_text(encoding="utf-8"))
                if previous["parameters"] != self.cfg or previous["annotation_sha256"] != self.annotation_hash:
                    raise ValueError("Reference final-mask configuration mismatch.")
                self.reference_postfilter = post
        self.all_records = records
        # Smoke mode uses separate artifacts and is explicitly excluded from full-run claims.
        self.records = ([r for split in ("train", "val")
                         for r in [q for q in records if q["split"] == split][:2]]
                        if self.smoke else records)
        self.train_records = [r for r in self.records if r["split"] == "train"]
        self.val_records = [r for r in self.records if r["split"] == "val"]
        if ({r["group"] for r in self.train_records} & {r["group"] for r in self.val_records}):
            raise AssertionError("An observation date crossed the split.")
        self.by_name = {r["name"]: r for r in self.records}
        self.signature = payload_hash({"version": PIPELINE_VERSION, "helpers": REFERENCE_HELPERS_SHA256,
                                       "implementation": IMPLEMENTATION_SHA256 if multiview else LEGACY_IMPLEMENTATION_SHA256,
                                       "annotation_sha256": self.annotation_hash, "filters": self.cfg,
                                       "records": self.records, "smoke": self.smoke})
        for folder in ("prepared/images", "prepared/candidates", "prepared/annotators", "prepared/metadata",
                       "checkpoints", "predictions", "comparisons", "tables"):
            (self.out / folder).mkdir(parents=True, exist_ok=True)
        atomic_json(self.out / "experiment.json", {"signature": self.signature, "smoke": self.smoke,
                    "annotation_sha256": self.annotation_hash, "filter_config": self.cfg,
                    "multiview": multiview,
                    "input": "original, CLAHE, normalized training examples" if multiview else "best-normalized image only",
                    "split": "observation-date groups, seed 42, 20% validation, train/ sources only",
                    "records": self.records})
        self.inventory = pd.DataFrame([{"image": r["name"], "split": r["split"],
                            "annotators": len(r["image_ids"]),
                            "instances": sum(len(self.annotations[v]) for v in r["image_ids"])}
                            for r in self.records])
        self.inventory.to_csv(self.out / "tables/inventory.csv", index=False)

    def paths(self, record):
        stem = Path(record["name"]).stem
        root = self.out / "prepared"
        return {**({"clahe": root / "clahe" / f"{stem}.png"} if self.multiview and record["split"] == "train" else {}),
                "image": root / "images" / f"{stem}.png",
                "candidate": root / "candidates" / f"{stem}.png",
                "metadata": root / "metadata" / f"{stem}.json",
                "targets": {view: root / "annotators" / f"{view}.png" for view in record["image_ids"]}}

    def ground_truth(self, record, view):
        if view not in record["image_ids"]:
            raise ValueError("Annotator view belongs to another physical image.")
        return [seg_decode_gt(a, (2048, 2048))
                for a in sorted(self.annotations[view], key=lambda a: str(a["id"]))]

    def prepare_one(self, record):
        paths = self.paths(record)
        source = self.data / record["source"]
        source_hash = seg_sha256(source)
        files = [paths["image"], paths["candidate"], *paths["targets"].values()]
        if "clahe" in paths:
            files.append(paths["clahe"])
        if paths["metadata"].is_file():
            saved = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            if (saved.get("signature") == self.signature and saved.get("source_sha256") == source_hash
                    and all(p.is_file() and seg_sha256(p) == saved["output_sha256"].get(p.name + ":" + p.parent.name)
                            for p in files)):
                return saved
        corrected = disk_mask = disk = None
        if self.reference:
            base = self.reference / record["split"]
            meta_path = base / "metadata" / Path(record["name"]).with_suffix(".json")
            float_path = base / "float_stages" / Path(record["name"]).with_suffix(".npz")
            if meta_path.is_file() and float_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (meta["source_sha256"] != source_hash or meta["source"] != record["source"]
                        or set(meta["image_ids"]) != set(record["image_ids"])
                        or meta["pipeline_sha256"] != self.reference_baseline["pipeline_sha256"]):
                    raise ValueError(f"Reference source provenance mismatch: {record['name']}")
                disk = meta["disk"]
                disk_mask = seg_load_binary(base / "disk_mask" / record["output_name"], (2048, 2048))
                with np.load(float_path, allow_pickle=False) as archive:
                    corrected = archive["corrected"]
        if corrected is None:
            with Image.open(source) as img:
                if np.asarray(img).dtype != np.uint8 or img.size != (2048, 2048):
                    raise ValueError(f"Unsupported source shape/dtype: {source}")
                gray = np.asarray(img.convert("L")).copy()
            disk, rho, disk_mask = detect_solar_disk(gray, self.cfg)
            # Reference preprocess_image applies median to the original, then masks it.
            median = cv2.medianBlur(gray, self.cfg["median_kernel"])
            median[~disk_mask] = 0
            radial, _, _ = radial_correction(median, rho, disk_mask, self.cfg)
            corrected, _, _ = polynomial_correction(radial, disk_mask, disk, self.cfg)
        if corrected.shape != (2048, 2048) or not np.isfinite(corrected).all():
            raise ValueError("Invalid corrected native image.")
        clahe_input, _ = prepare_fixed_clahe_input(corrected, disk_mask, self.cfg["normalization_percentiles"])
        clahe = apply_clahe_setting(clahe_input, disk_mask,
                    {"clip_limit": self.cfg["clahe_clip_limit"], "tile_grid": self.cfg["clahe_grid"]})
        enhanced, normalization = normalized_enhanced_from_clahe(
                    clahe, disk_mask, self.cfg["post_clahe_normalization_percentiles"])
        kernel = np.asarray(self.cfg["signed_laplacian_variant"]["effective_kernel"], np.float32)
        _, eligible, raw, thresholds = adaptive_candidates_with_signed_kernel(enhanced, disk_mask, self.cfg, kernel)
        before = conservative_closing(raw, eligible, self.cfg)
        b, e = self.cfg["annotation_area_filter"], self.cfg["radius_edge_filter"]
        after, _, _, _, _, _, audit = combined_conditions(before, disk,
                b["minimum_candidate_area_px"], b["maximum_candidate_area_px"],
                b["maximum_candidate_bbox_span_px"], e["minimum_edge_width_px"], e["edge_width_radius_fraction"])
        reference_equal = None
        if self.reference_postfilter:
            old = seg_load_binary(self.reference_postfilter / "native_after" / record["output_name"], (2048, 2048))
            reference_equal = bool(np.array_equal(after, old))
            if not reference_equal:
                raise AssertionError(f"Full filter pipeline differs from reference: {record['name']}")
        if self.multiview:
            # The reference candidate above uses its historical median filter.
            # Start the network branch from the original grayscale pixels.
            with Image.open(source) as img:
                gray = np.asarray(img.convert("L"))
            yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
            rho = (np.hypot(xx - disk["cx"], yy - disk["cy"]) / disk["radius"]).astype(np.float32)
            radial, _, _ = radial_correction(gray, rho, disk_mask, self.cfg)
            corrected, _, _ = polynomial_correction(radial, disk_mask, disk, self.cfg)
            clahe_input, _ = prepare_fixed_clahe_input(corrected, disk_mask, self.cfg["normalization_percentiles"])
            clahe = apply_clahe_setting(clahe_input, disk_mask,
                {"clip_limit": self.cfg["clahe_clip_limit"], "tile_grid": self.cfg["clahe_grid"]})
            enhanced, normalization = normalized_enhanced_from_clahe(
                clahe, disk_mask, self.cfg["post_clahe_normalization_percentiles"])
            if "clahe" in paths:
                write_png(paths["clahe"], clahe)
        write_png(paths["image"], enhanced)
        write_png(paths["candidate"], after.astype(np.uint8) * 255)
        foreground = {}
        for view, path in paths["targets"].items():
            # Union only instances belonging to ONE annotator. Never union annotators.
            masks = self.ground_truth(record, view)
            union = np.zeros((2048, 2048), bool)
            for mask in masks:
                if not mask.any():
                    raise ValueError(f"Empty original instance in {view}")
                union |= mask
            write_png(path, union.astype(np.uint8) * 255)
            foreground[view] = int(union.sum())
        result = {"signature": self.signature, "source_sha256": source_hash, "source": record["source"],
                  "disk": disk, "normalization": normalization, "thresholds": thresholds,
                  "conditions": audit, "reference_candidates_identical": reference_equal,
                  "foreground_pixels_per_annotator": foreground,
                  "output_sha256": {p.name + ":" + p.parent.name: seg_sha256(p) for p in files}}
        atomic_json(paths["metadata"], result)
        return result

    def prepare(self, workers=4):
        started = time.perf_counter()
        results = []
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = {pool.submit(self.prepare_one, r): r for r in self.records}
            for future in as_completed(futures):
                results.append(future.result())  # Fail on every missing or mismatched source.
                if len(results) % 25 == 0 or len(results) == len(self.records):
                    print(f"Prepared {len(results)}/{len(self.records)} annotated images", flush=True)
        audit = pd.DataFrame([{"image": Path(r["source"]).name,
                               "reference_identical": r["reference_candidates_identical"], **r["conditions"]}
                              for r in results])
        audit.to_csv(self.out / "tables/filter_audit.csv", index=False)
        means = []
        for r in self.train_records:
            meta = json.loads(self.paths(r)["metadata"].read_text(encoding="utf-8"))
            means.append(np.mean(list(meta["foreground_pixels_per_annotator"].values())) / (2048 ** 2))
        fraction = float(np.mean(means))
        if not 0 < fraction < 1:
            raise ValueError("Invalid foreground frequency in training targets.")
        self.pos_weight = float(np.clip((1 - fraction) / fraction, 1, 20))
        atomic_json(self.out / "preparation_complete.json", {"signature": self.signature,
                    "images": len(results), "training_foreground_fraction": fraction,
                    ("frequency_weight_capped_at_20" if self.multiview else "bce_positive_weight"): self.pos_weight,
                    "seconds": time.perf_counter() - started,
                    "reference_identical_images": int(audit.reference_identical.fillna(False).sum())})
        return audit


def write_png(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), array, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError(f"Could not write {path}")


class AnnotatorDataset(Dataset):
    """Cycle annotators per physical image. All training variants share the target."""

    def __init__(self, experiment, records, augment=False, seed=42):
        self.experiment, self.records = experiment, list(records)
        self.augment, self.seed, self.epoch = augment, seed, 0
        self.variants = ("original", "clahe", "image") if experiment.multiview else ("image",)
        if experiment.multiview and any(r["split"] != "train" for r in self.records):
            raise ValueError("Training variants require train-split records")

    def __len__(self):
        return len(self.records) * len(self.variants)

    def __getitem__(self, index):
        record_index, variant_index = divmod(index, len(self.variants))
        r = self.records[record_index]
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + index)
        paths = self.experiment.paths(r)
        views = r["image_ids"]
        offset = int(hashlib.sha256((str(self.seed) + r["name"]).encode()).hexdigest()[:8], 16)
        view = views[(offset + self.epoch) % len(views)]
        variant = self.variants[variant_index]
        if variant == "original":
            with Image.open(self.experiment.data / r["source"]) as source:
                image = np.array(source.convert("L"))
        else:
            image = cv2.imread(str(paths[variant]), cv2.IMREAD_GRAYSCALE)
        target = cv2.imread(str(paths["targets"][view]), cv2.IMREAD_GRAYSCALE)
        if image is None or target is None or image.shape != (2048, 2048) or target.shape != image.shape:
            raise ValueError(f"Missing or invalid prepared image/target: {r['name']}")
        if self.augment:
            k = int(rng.integers(4))
            image, target = np.rot90(image, k), np.rot90(target, k)
            if rng.random() < .5:
                image, target = np.fliplr(image), np.fliplr(target)
            if self.experiment.multiview:
                # Pointwise gamma and gain preserve spatial detail and the binary target.
                gamma, gain = rng.uniform(.9, 1.1), rng.uniform(.95, 1.05)
                lut = np.rint(255 * np.clip(gain * (np.arange(256) / 255.) ** gamma, 0, 1)).astype(np.uint8)
                image = lut[image]
        return (torch.from_numpy(np.ascontiguousarray(image[None])).float().div_(255),
                torch.from_numpy(np.ascontiguousarray(target[None] > 0)).float())


class DoubleConv(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        groups = min(4, channels_out)
        self.layers = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels_out), nn.ReLU(inplace=True),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.layers(x)


class ThreeLevelUNet(nn.Module):
    """2048 -> 1024 -> 512 -> 256 bottleneck -> 512 -> 1024 -> 2048."""
    def __init__(self, base_channels=8):
        super().__init__()
        if base_channels < 4 or base_channels % 4:
            raise ValueError("BASE_CHANNELS must be a positive multiple of 4, at least 4.")
        c = base_channels
        self.encoder1, self.encoder2, self.encoder3 = DoubleConv(1, c), DoubleConv(c, 2*c), DoubleConv(2*c, 4*c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(4*c, 8*c)
        self.decoder3, self.decoder2, self.decoder1 = DoubleConv(12*c, 4*c), DoubleConv(6*c, 2*c), DoubleConv(3*c, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError("Expected B x 1 x H x W, with H and W divisible by 8.")
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        z = self.bottleneck(self.pool(e3))
        z = self.decoder3(torch.cat([F.interpolate(z, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], 1))
        z = self.decoder2(torch.cat([F.interpolate(z, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1))
        z = self.decoder1(torch.cat([F.interpolate(z, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1))
        return self.head(z)


def segmentation_loss(logits, target, positive_weight, dice_weight=.5):
    logits, target = logits.float(), target.float()
    weight = torch.as_tensor(positive_weight, device=logits.device, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    probability = logits.sigmoid()
    intersection = (probability * target).sum((1, 2, 3))
    dice = (2 * intersection + 1) / (probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return (1 - dice_weight) * bce + dice_weight * (1 - dice).mean()


def model_signature(experiment, settings):
    return payload_hash({"experiment": experiment.signature,
                         "settings": {k: v for k, v in settings.items()
                                      if k not in ("epochs", "resume", "validation_workers")}})


def log_progress(experiment, message):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    print(line, flush=True)
    with (experiment.out / "training.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def prediction_mask(probability, threshold, min_area):
    mask = probability >= threshold
    if min_area <= 1:
        return mask
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    keep = np.bincount(labels.ravel()) >= min_area
    keep[0] = False
    return keep[labels]


def _score_validation_image(experiment, record, probability):
    """CPU only. Share the prediction labels across this image's annotators."""
    mask = prediction_mask(probability, experiment.threshold, experiment.min_area)
    labels = seg_candidates_to_instances(mask)[0]
    views = []
    for view in record["image_ids"]:
        row, _, _, truth = seg_evaluate(labels, experiment.ground_truth(record, view))
        views.append((truth, row["pixel_dice"], row["pq"]))
    return views


@torch.inference_mode()
def validate_model(model, experiment, device, amp, settings):
    model.eval()
    records = experiment.val_records
    requested = settings.get("validation_workers", min(8, os.cpu_count() or 1))
    if type(requested) is not int or requested < 1 or not records:
        raise ValueError("Validation requires a positive integer worker count and at least one image.")
    workers = min(requested, len(records))
    started = time.perf_counter()
    log_progress(experiment, f"Validation: {len(records)} images, {workers} CPU scoring worker(s)")
    pending, scores = deque(), []

    def finish_oldest():
        # Consume in dataset order so thread scheduling cannot change the reduction.
        logits, future = pending.popleft()
        views = []
        for truth, dice, pq in future.result():
            y = torch.from_numpy(truth[None, None]).to(device, dtype=torch.float32)
            loss = segmentation_loss(logits, y, settings["positive_weight"], settings["dice_weight"])
            views.append((float(loss), dice, pq))
        scores.append(np.mean(views, axis=0))

    # One owner handles the model and loss. Keep at most one native-grid image
    # per worker in flight, including its logits and returned annotator unions.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="unet-val-pq") as pool:
        try:
            for record in records:
                if len(pending) == workers:
                    finish_oldest()
                path = experiment.paths(record)["image"]
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape != tuple(record["coco_shape"]):
                    raise ValueError(f"Missing or invalid validation image: {path}")
                x = torch.from_numpy(image[None, None]).to(device, dtype=torch.float32).div_(255)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x)
                probability = logits.sigmoid().float()[0, 0].cpu().numpy()
                pending.append((logits, pool.submit(_score_validation_image, experiment, record, probability)))
            while pending:
                finish_oldest()
        finally:
            for _, future in pending:
                future.cancel()
    values = np.mean(scores, axis=0)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite validation loss or score")
    log_progress(experiment, f"Validation finished in {time.perf_counter() - started:.2f}s")
    return tuple(map(float, values))


def atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_unet(experiment, settings):
    seed_everything(settings["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and settings["amp"]
    if device.type == "cpu" and not experiment.smoke:
        raise RuntimeError("Full native training needs a CUDA PyTorch kernel; current Python is " + sys.executable)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = ThreeLevelUNet(settings["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=0,
                                                           threshold=1e-6, threshold_mode="abs", min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    initial_path = settings["initial_checkpoint"]
    initial_hash = seg_sha256(Path(initial_path)) if initial_path else None
    settings = {**settings, "initial_sha256": initial_hash, "threshold": experiment.threshold,
                "min_area": experiment.min_area, "training_views": ["original", "clahe", "normalized"]}
    signature = model_signature(experiment, settings)
    last, best_path = experiment.out / "checkpoints/last.pt", experiment.out / "checkpoints/best.pt"
    history, stale, start = [], 0, 0
    if settings["resume"] and last.is_file():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Checkpoint belongs to a different dataset, architecture or training configuration.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, stale, start = state["history"], state["stale"], state["epoch"]
        initial_metrics, best_pq, best_dice = state["initial_metrics"], state["best_pq"], state["best_dice"]
    else:
        if initial_path:
            initial = torch.load(initial_path, map_location="cpu", weights_only=True)
            model.load_state_dict(initial["model"])
        _, initial_dice, initial_pq = validate_model(model, experiment, device, amp, settings)
        initial_metrics = {"pq": initial_pq, "dice": initial_dice}
        best_pq, best_dice = initial_pq, initial_dice
        atomic_checkpoint(best_path, {"signature": signature, "epoch": 0, "model": model.state_dict(),
            "best_pq": best_pq, "best_dice": best_dice, "base_channels": settings["base_channels"],
            "threshold": experiment.threshold, "min_area": experiment.min_area,
            "experiment_signature": experiment.signature})
        log_progress(experiment, f"Before training: validation PQ={best_pq:.5f}, Dice={best_dice:.5f}")
    atomic_json(experiment.out / "training_settings.json", {"signature": signature, **settings,
                "device": str(device), "torch": torch.__version__, "python": sys.executable,
                "parameters": sum(p.numel() for p in model.parameters()), "initial_metrics": initial_metrics})
    dataset = AnnotatorDataset(experiment, experiment.train_records, augment=True, seed=settings["seed"])
    # num_workers=0 is intentional: the notebook works on Windows without pickling notebook classes.
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0,
                        pin_memory=device.type == "cuda")
    log_progress(experiment, f"Training {len(dataset)} full 2048 images per epoch; validation={len(experiment.val_records)}; device={device}; start_epoch={start}")
    for epoch in range(start, settings["epochs"]):
        if stale >= settings["patience"]:
            break
        seed_everything(settings["seed"] + epoch)
        dataset.epoch = epoch
        model.train()
        started, total_loss = time.perf_counter(), 0.
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # Divide the final, possibly short accumulation group by its actual size.
            group_start = ((step - 1) // settings["accumulation"]) * settings["accumulation"]
            group_size = min(settings["accumulation"], len(loader) - group_start)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = segmentation_loss(logits, y, settings["positive_weight"], settings["dice_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch+1}, step {step}")
            scaler.scale(loss / group_size).backward()
            total_loss += float(loss.detach())
            if step % settings["accumulation"] == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if step % 50 == 0 or step == len(loader):
                log_progress(experiment, f"epoch {epoch+1}/{settings['epochs']} step {step}/{len(loader)} mean_loss={total_loss/step:.5f} elapsed={time.perf_counter()-started:.0f}s")
        val_loss, val_dice, val_pq = validate_model(model, experiment, device, amp, settings)
        improved = val_dice >= initial_metrics["dice"] and (val_pq, val_dice) > (best_pq, best_dice)
        best_pq, best_dice, stale = (val_pq, val_dice, 0) if improved else (best_pq, best_dice, stale + 1)
        scheduler.step(val_pq)
        row = {"epoch": epoch+1, "train_loss": total_loss/len(loader), "val_loss": val_loss,
               "val_dice": val_dice, "val_pq": val_pq, "next_learning_rate": float(optimizer.param_groups[0]["lr"]),
               "seconds": time.perf_counter()-started}
        history.append(row)
        state = {"signature": signature, "epoch": epoch+1, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "history": history, "best_dice": best_dice, "stale": stale,
                 "best_pq": best_pq, "initial_metrics": initial_metrics,
                 "threshold": experiment.threshold, "min_area": experiment.min_area,
                 "base_channels": settings["base_channels"], "experiment_signature": experiment.signature}
        if improved:
            atomic_checkpoint(best_path, state)
        atomic_checkpoint(last, state)
        pd.DataFrame(history).to_csv(experiment.out / "tables/training_history.csv", index=False)
        log_progress(experiment, f"Epoch {epoch+1}: train_loss={row['train_loss']:.5f} val_Dice={val_dice:.5f} val_PQ={val_pq:.5f}")
    if not best_path.is_file():
        raise RuntimeError("No trained checkpoint exists; train for at least one epoch.")
    best = torch.load(best_path, map_location=device, weights_only=True)
    if best["signature"] != signature:
        raise ValueError("Best checkpoint configuration mismatch.")
    model.load_state_dict(best["model"])
    model.eval()
    atomic_json(experiment.out / "training_complete.json", {"signature": signature, "smoke": experiment.smoke,
                "epochs_completed": len(history), "best_epoch": best["epoch"], "best_val_dice": best["best_dice"],
                "best_val_pq": best["best_pq"], "initial_metrics": initial_metrics,
                "checkpoint_sha256": seg_sha256(best_path), "early_stopped": stale >= settings["patience"]})
    return model, pd.DataFrame(history), device


SCORE_COLUMNS = ["pq", "sq", "rq", "pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall",
                 "instance_precision", "instance_recall"]


def _inference_paths(experiment, record):
    stem = Path(record["name"]).stem
    folder = experiment.out / "predictions"
    return (folder / f"{stem}_unet.png", folder / f"{stem}_probability.png", folder / f"{stem}.json")


def _load_inference_record(experiment, record, checkpoint_hash, reuse_predictions):
    """Runs in an I/O worker. No CUDA context or model is created in this worker."""
    mask_path, probability_path, journal_path = _inference_paths(experiment, record)
    if reuse_predictions and journal_path.is_file():
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if (journal.get("checkpoint_sha256") == checkpoint_hash and journal.get("signature") == experiment.signature
                and journal.get("threshold", .5) == getattr(experiment, "threshold", .5)
                and journal.get("min_area", 0) == getattr(experiment, "min_area", 0)
                and mask_path.is_file() and probability_path.is_file()
                and seg_sha256(mask_path) == journal.get("mask_sha256")
                and seg_sha256(probability_path) == journal.get("probability_sha256")):
            return record, None, journal["rows"]
    image = cv2.imread(str(experiment.paths(record)["image"]), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != tuple(record["coco_shape"]):
        raise ValueError(f"Missing or invalid normalized image: {record['name']}")
    return record, image, None


def _prefetch_inference_records(experiment, checkpoint_hash, workers, capacity, reuse_predictions):
    """Bound the number of loaded native images; work on Windows notebook kernels."""
    iterator = iter(experiment.records)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="unet-load") as pool:
        pending = deque()

        def submit_next():
            record = next(iterator, None)
            if record is not None:
                pending.append(pool.submit(_load_inference_record, experiment, record,
                                           checkpoint_hash, reuse_predictions))

        for _ in range(capacity):
            submit_next()
        while pending:
            result = pending.popleft().result()
            submit_next()
            yield result


@torch.inference_mode()
def _forward_inference_batch(model, loaded, device, amp, profile):
    """One GPU owner; CPU workers never duplicate model weights or CUDA state."""
    try:
        array = np.stack([image for _, image, _ in loaded])[:, None]
        x = torch.from_numpy(array)
        if device.type == "cuda":
            x = x.pin_memory()
        x = x.to(device, dtype=torch.float32, non_blocking=device.type == "cuda").div_(255)
        if device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            started = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            probabilities = model(x).sigmoid().float()
        if device.type == "cuda":
            end.record()
        result = probabilities[:, 0].cpu().numpy()
        profile["network_forward_seconds"] += (start.elapsed_time(end) / 1000 if device.type == "cuda"
                                               else time.perf_counter() - started)
        profile["forward_batches"] += 1
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite predicted probability.")
        return [result[i] for i in range(len(loaded))]
    except torch.cuda.OutOfMemoryError:
        if len(loaded) == 1:
            raise
        # Drop failed CUDA intermediates before retrying the smaller batches.
        x = probabilities = None
    torch.cuda.empty_cache()
    profile["oom_retries"] += 1
    middle = max(1, len(loaded) // 2)
    profile["effective_batch_size"] = min(profile["effective_batch_size"], middle)
    return (_forward_inference_batch(model, loaded[:middle], device, amp, profile)
            + _forward_inference_batch(model, loaded[middle:], device, amp, profile))


def _score_inference_record(experiment, record, probability, checkpoint_hash):
    """CPU worker: native PNG encoding, connected components and original GT/PQ.

    OpenCV, NumPy and SciPy do the heavy native work in these threads. Keeping
    OpenCV/BLAS at one thread per worker avoids oversubscribing the CPU. Threads
    also avoid pickling notebook-defined classes on Windows.
    """
    started = time.perf_counter()
    mask_path, probability_path, journal_path = _inference_paths(experiment, record)
    threshold, min_area = getattr(experiment, "threshold", .5), getattr(experiment, "min_area", 0)
    prediction = prediction_mask(probability, threshold, min_area)
    write_png(mask_path, prediction.astype(np.uint8)*255)
    write_png(probability_path, np.rint(probability * 65535).astype(np.uint16))
    candidate = seg_load_binary(experiment.paths(record)["candidate"], tuple(record["coco_shape"]))
    labels = {"Candidates after all conditions": seg_candidates_to_instances(candidate)[0],
              "U-Net output": seg_candidates_to_instances(prediction)[0]}
    image_rows = []
    for view in record["image_ids"]:
        masks = experiment.ground_truth(record, view)
        for method, lab in labels.items():
            score, _, _, _ = seg_evaluate(lab, masks)
            image_rows.append({"image": record["name"], "source": record["source"], "split": record["split"],
                               "annotator": view, "method": method, **score})
    clean_rows = json.loads(pd.DataFrame(image_rows).to_json(orient="records", double_precision=15))
    atomic_json(journal_path, {"signature": experiment.signature, "checkpoint_sha256": checkpoint_hash,
                "threshold": threshold, "min_area": min_area,
                "runtime_source_sha256": globals().get("RUNTIME_IMPLEMENTATION_SHA256", IMPLEMENTATION_SHA256),
                "mask_sha256": seg_sha256(mask_path), "probability_sha256": seg_sha256(probability_path),
                "rows": clean_rows})
    return image_rows, time.perf_counter() - started


@torch.inference_mode()
def compare_predictions(model, experiment, device, amp=True, batch_size=2, workers=4,
                        loader_workers=2, reuse_predictions=True):
    """Overlap prefetched GPU batches with bounded multicore scoring/PNG encoding."""
    if any(isinstance(v, bool) or int(v) != v or v < 1 for v in (batch_size, workers, loader_workers)):
        raise ValueError("Inference batch size and worker counts must be positive integers.")
    batch_size, workers, loader_workers = map(int, (batch_size, workers, loader_workers))
    model.eval()
    checkpoint_hash = seg_sha256(experiment.out / "checkpoints/best.pt")
    rows, pending, batch = [], set(), []
    started = time.perf_counter()
    profile = {"requested_batch_size": batch_size, "effective_batch_size": batch_size,
               "scoring_workers": workers, "loader_workers": loader_workers,
               "network_forward_seconds": 0., "cpu_worker_seconds_sum": 0.,
               "forward_batches": 0, "oom_retries": 0, "cached_images": 0,
               "inferred_images": 0, "completed_images": 0}

    def finished(image_rows):
        rows.extend(image_rows)
        profile["completed_images"] += 1
        count = profile["completed_images"]
        if count % 25 == 0 or count == len(experiment.records):
            log_progress(experiment, f"Compared {count}/{len(experiment.records)} annotated images")

    def drain(block=False):
        if not pending:
            return
        done, _ = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in done:
            image_rows, seconds = future.result()  # Propagate worker failures; never report partial success.
            pending.remove(future)
            profile["cpu_worker_seconds_sum"] += seconds
            finished(image_rows)

    def predict_and_submit(pool):
        probabilities = _forward_inference_batch(model, batch, device, amp, profile)
        for (record, _, _), probability in zip(batch, probabilities):
            # At most two scoring jobs per worker, plus the current GPU batch.
            while len(pending) >= 2 * workers:
                drain(block=True)
            pending.add(pool.submit(_score_inference_record, experiment, record, probability, checkpoint_hash))
            profile["inferred_images"] += 1
        batch.clear()
        drain()

    log_progress(experiment, f"Inference: GPU batch={batch_size}; CPU scoring workers={workers}; input workers={loader_workers}")
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="unet-score") as pool:
        loaded = _prefetch_inference_records(experiment, checkpoint_hash, loader_workers,
                                            max(2 * batch_size, loader_workers), reuse_predictions)
        try:
            for item in loaded:
                if item[2] is not None:
                    profile["cached_images"] += 1
                    finished(item[2])
                else:
                    batch.append(item)
                    if len(batch) >= profile["effective_batch_size"]:
                        predict_and_submit(pool)
                drain()
            if batch:
                predict_and_submit(pool)
            while pending:
                drain(block=True)
        finally:
            loaded.close()
            for future in pending:
                future.cancel()
    # Completion order is nondeterministic; output table order is stable.
    order = {r["name"]: i for i, r in enumerate(experiment.records)}
    rows.sort(key=lambda row: (order[row["image"]], row["annotator"], row["method"]))
    metrics = pd.DataFrame(rows)
    expected = 2 * sum(len(r["image_ids"]) for r in experiment.records)
    if len(metrics) != expected or metrics.duplicated(["image", "annotator", "method"]).any():
        raise AssertionError("Incomplete or duplicate comparison rows.")
    # Coerce undefined JSON nulls back to numeric NaN before aggregation.
    for column in SCORE_COLUMNS:
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
    per_image = metrics.groupby(["split", "image", "method"], sort=False)[SCORE_COLUMNS].mean().reset_index()
    summary = per_image.groupby(["split", "method"])[SCORE_COLUMNS].mean().reset_index()
    counts = per_image.groupby(["split", "method"]).size().rename("images").reset_index()
    summary = summary.merge(counts, on=["split", "method"], validate="one_to_one")
    for name, frame in [("metrics_per_annotator", metrics), ("metrics_per_image", per_image), ("summary", summary)]:
        frame.to_csv(experiment.out / "tables" / f"{name}.csv", index=False)
    atomic_json(experiment.out / "comparison_complete.json", {"signature": experiment.signature,
                "smoke": experiment.smoke, "images": len(experiment.records), "metric_rows": expected,
                "checkpoint_sha256": checkpoint_hash, "threshold": getattr(experiment, "threshold", .5),
                "min_area": getattr(experiment, "min_area", 0),
                "instance_rule": "8-connected predicted masks; original independent GT instances; one-to-one IoU > 0.5"})
    profile["total_seconds"] = time.perf_counter() - started
    profile["completed_images_per_second"] = len(experiment.records) / profile["total_seconds"]
    profile["runtime_source_sha256"] = globals().get("RUNTIME_IMPLEMENTATION_SHA256", IMPLEMENTATION_SHA256)
    atomic_json(experiment.out / "tables/inference_profile.json", profile)
    log_progress(experiment, f"Inference comparison finished in {profile['total_seconds']:.2f}s; "
                 f"{profile['inferred_images']} inferred, {profile['cached_images']} cached; "
                 f"{profile['completed_images_per_second']:.2f} images/s")
    return metrics, per_image, summary


def show_architecture(model, device):
    sizes = []
    handles = [module.register_forward_hook(lambda m, i, o, label=name: sizes.append(
                {"stage": label, "tensor_shape": list(o.shape)}))
               for name, module in [("Encoder 1", model.encoder1), ("Encoder 2", model.encoder2),
                                    ("Encoder 3", model.encoder3), ("Bottleneck", model.bottleneck),
                                    ("Decoder 3", model.decoder3), ("Decoder 2", model.decoder2),
                                    ("Decoder 1", model.decoder1), ("Output", model.head)]]
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(torch.zeros(1, 1, 2048, 2048, device=device))
        assert tuple(output.shape) == (1, 1, 2048, 2048)
    finally:
        for h in handles:
            h.remove()
    return pd.DataFrame(sizes)


def plot_history(history, experiment):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    axes[0].plot(history.epoch, history.train_loss, label="Training")
    axes[0].plot(history.epoch, history.val_loss, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="BCE + Dice loss")
    axes[0].legend()
    axes[1].plot(history.epoch, history.val_dice, marker="o", label="Dice")
    axes[1].plot(history.epoch, history.val_pq, marker="s", label="PQ")
    axes[1].set(xlabel="Epoch", ylabel="Validation score", ylim=(0, 1))
    axes[1].legend()
    fig.savefig(experiment.out / "comparisons/training_history.png", dpi=130)
    plt.show()
    plt.close(fig)


def show_three_way(record, experiment, per_image):
    paths = experiment.paths(record)
    image = cv2.imread(str(paths["image"]), cv2.IMREAD_GRAYSCALE)
    candidate = seg_load_binary(paths["candidate"], (2048, 2048))
    pred_path = experiment.out / "predictions" / f"{Path(record['name']).stem}_unet.png"
    prediction = seg_load_binary(pred_path, (2048, 2048))
    scores = per_image.loc[per_image.image == record["name"]].set_index("method")
    fig, axes = plt.subplots(len(record["image_ids"]), 3, figsize=(18, 6 * len(record["image_ids"])),
                             squeeze=False, constrained_layout=True)
    for row, view in enumerate(record["image_ids"]):
        truth = seg_load_binary(paths["targets"][view], (2048, 2048))
        for col, (title, mask) in enumerate([("Annotator mask", truth),
                ("Candidates after all conditions", candidate), ("U-Net output", prediction)]):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            overlay = np.zeros((*mask.shape, 4), np.float32)
            overlay[mask] = [0.1, 1., .3, .65]
            ax.imshow(overlay, interpolation="nearest")
            ax.set_title(title + (f"\n{view}" if col == 0 else
                f"\nMean annotator Dice={scores.loc[title, 'pixel_dice']:.3f}, PQ={scores.loc[title, 'pq']:.3f}"))
            ax.axis("off")
    fig.suptitle(f"{record['name']} | {record['split']} | best-normalized image background", fontsize=15)
    destination = experiment.out / "comparisons" / f"{Path(record['name']).stem}_three_way.png"
    fig.savefig(destination, dpi=120)
    plt.show()
    plt.close(fig)
    return destination


def show_stage_preview(record, experiment):
    paths = experiment.paths(record)
    with Image.open(experiment.data / record["source"]) as im:
        original = np.asarray(im.convert("L"))
    normalized = cv2.imread(str(paths["image"]), cv2.IMREAD_GRAYSCALE)
    candidate = seg_load_binary(paths["candidate"], (2048, 2048))
    panels = [("Original", original)]
    if "clahe" in paths:
        panels.append(("CLAHE", cv2.imread(str(paths["clahe"]), cv2.IMREAD_GRAYSCALE)))
    panels.extend([("Normalized", normalized), ("Filtered candidates", candidate)])
    fig, axes = plt.subplots(1, len(panels), figsize=(18, 6), constrained_layout=True)
    for ax, (title, a) in zip(axes, panels):
        ax.imshow(a, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.show()
    plt.close(fig)


def comparison_report(experiment, summary, per_image, history, preview_count=4):
    import html
    selected = experiment.val_records[:max(1, preview_count)]
    image_files = [show_three_way(r, experiment, per_image) for r in selected]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    val = summary.loc[summary.split == "val"].set_index("method")
    for ax, metric in zip(axes, ("pixel_dice", "pq")):
        ax.bar(["Candidates", "U-Net"], [val.loc[m, metric] for m in ("Candidates after all conditions", "U-Net output")],
               color=["#167c8e", "#ea8b37"])
        ax.set(title="Validation " + ("Dice" if metric == "pixel_dice" else "PQ"), ylim=(0, 1))
    fig.savefig(experiment.out / "comparisons/validation_metrics.png", dpi=130)
    plt.show()
    plt.close(fig)
    status = json.loads((experiment.out / "training_complete.json").read_text())
    title = "SMOKE EXECUTION ONLY" if experiment.smoke else "Annotated-training-source U-Net experiment"
    report = ("<!doctype html><html><head><meta charset='utf-8'><title>U-Net comparison</title>"
              "<style>body{font:16px system-ui;margin:32px auto;max-width:1800px;padding:0 24px}"
              "img{max-width:100%}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}</style>"
              f"</head><body><h1>{title}</h1><p>Completed {len(history)} epochs; best epoch {status['best_epoch']}. "
              "Only annotated images inside train/ were used. Training scores describe fitted data. "
              "Validation selected the checkpoint and is not an independent final test. "
              "Each original annotator is scored separately; annotators are averaged within image, then images equally.</p>"
              "<p>Training uses original, CLAHE and normalized grayscale images. Inference uses the normalized image. "
              f"U-Net masks use threshold {experiment.threshold} and minimum area {experiment.min_area} pixels. "
              f"Initial validation PQ {status['initial_metrics']['pq']:.4f} and Dice {status['initial_metrics']['dice']:.4f}. "
              f"Selected validation PQ {status['best_val_pq']:.4f} and Dice {status['best_val_dice']:.4f}. Instance scores use predicted "
              "8-connected components and one-to-one IoU &gt; 0.5; touching filaments can remain merged.</p>"
              + summary.round(4).to_html(index=False)
              + "<h2>Training</h2><img src='comparisons/training_history.png'>"
              + "<h2>Validation comparison</h2><img src='comparisons/validation_metrics.png'>"
              + "".join(f"<h2>{html.escape(p.stem)}</h2><a href='{p.relative_to(experiment.out).as_posix()}'>"
                        f"<img src='{p.relative_to(experiment.out).as_posix()}'></a>" for p in image_files)
              + "<p>Full-resolution masks for every annotated source: prepared/annotators, prepared/candidates, predictions. "
              "All per-annotator and per-image metrics: tables/.</p></body></html>")
    destination = experiment.out / "comparison_report.html"
    destination.write_text(report, encoding="utf-8")
    return destination
