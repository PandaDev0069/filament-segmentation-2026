"""Post-processing and a false-detection filter for U-Net filament probability maps.

The pipeline is fitted on training images only and reported on validation images.

1. Post-processing: threshold the probability map, join 8-connected pieces that lie
   within ``merge_px`` of each other (a gap of up to about ``2 * merge_px``) into one
   instance, and drop instances smaller than ``min_area`` pixels.
2. False-detection filter: describe each instance (size, shape, probability, image
   contrast, position on the solar disk, overlap with the classical filter candidates),
   predict how likely an annotator's filament matches it at IoU > 0.5, and drop the
   instances below a tuned cutoff.

Scoring follows the project protocol: one-to-one matching at IoU > 0.5 against each
annotator separately, averaged over the annotators of an image, then over images.
PQ = SQ x RQ, where SQ is the mean IoU of matched pairs and RQ = TP / (TP + (FP + FN) / 2).
"""

import copy
import hashlib
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment

IMAGE_SHAPE = (2048, 2048)
# Background distance at which contrast is measured; a filament is a few tens of px wide.
BACKGROUND_KERNEL = 63
# Instances below this size are never kept, so they are not stored during tuning.
FLOOR_AREA = 20
FEATURES = (
    "log_area",
    "bbox_width",
    "bbox_height",
    "extent",
    "major_axis",
    "minor_axis",
    "elongation",
    "fill",
    "pieces",
    "prob_mean",
    "prob_std",
    "prob_max",
    "prob_min",
    "prob_high_fraction",
    "intensity_mean",
    "intensity_std",
    "contrast",
    "candidate_fraction",
    "radial_centroid",
    "radial_outer",
    "image_instances",
    "image_foreground",
)
SCORE_COLUMNS = (
    "pq",
    "sq",
    "rq",
    "instance_precision",
    "instance_recall",
    "pixel_dice",
)


# --------------------------------------------------------------------------------------
# Reference helpers, copied from the evaluation notebooks so scores match exactly.


def decode_annotation(annotation, shape=IMAGE_SHAPE):
    h, w = map(int, shape)
    s = copy.deepcopy(annotation["segmentation"])
    if isinstance(s, list):
        if not s:
            return np.zeros((h, w), bool)
        rle = coco_mask.merge(coco_mask.frPyObjects(s, h, w))
    elif isinstance(s, dict):
        if list(s["size"]) != [h, w]:
            raise ValueError("GT RLE dimensions disagree with original image.")
        if isinstance(s["counts"], list):
            rle = coco_mask.frPyObjects(s, h, w)
        else:
            if isinstance(s["counts"], str):
                s["counts"] = s["counts"].encode("ascii")
            rle = s
    else:
        raise ValueError("Unsupported GT segmentation format.")
    a = coco_mask.decode(rle)
    if a.ndim == 3:
        a = a.any(axis=2)
    if a.shape != (h, w):
        raise ValueError("Decoded GT has incorrect dimensions.")
    return a.astype(bool)


def match_instances(iou, threshold=0.5):
    """Maximum number of valid pairs, then maximum total IoU; no reused IDs."""
    iou = np.asarray(iou, dtype=float)
    if iou.ndim != 2 or not np.isfinite(iou).all() or np.any((iou < 0) | (iou > 1)):
        raise ValueError("Expected a finite GT-by-prediction IoU matrix in [0, 1].")
    if min(iou.shape) == 0:
        return []
    valid = iou > threshold
    bonus = min(iou.shape) + 1.0
    weight = np.where(valid, bonus + iou, 0.0)
    gt_ids, pred_ids = linear_sum_assignment(weight, maximize=True)
    return [
        (int(g), int(p), float(iou[g, p]))
        for g, p in zip(gt_ids, pred_ids)
        if valid[g, p]
    ]


def instance_scores(tp, fp, fn, sum_iou):
    denominator = tp + 0.5 * (fp + fn)
    return {
        "pq": float(sum_iou / denominator) if denominator else 0.0,
        "sq": float(sum_iou / tp) if tp else 0.0,
        "rq": float(tp / denominator) if denominator else 0.0,
        "instance_precision": float(tp / (tp + fp)) if tp + fp else np.nan,
        "instance_recall": float(tp / (tp + fn)) if tp + fn else np.nan,
    }


# --------------------------------------------------------------------------------------
# Data access


class FilamentData:
    """Records, annotations, prepared images and disk geometry of the frozen split."""

    def __init__(self, prepared_run, annotation_path):
        self.root = Path(prepared_run)
        manifest = json.loads((self.root / "experiment.json").read_text(encoding="utf-8"))
        self.records = manifest["records"]
        self.annotations = defaultdict(list)
        coco = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
        for annotation in coco["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)

    def split(self, name):
        return [r for r in self.records if r["split"] == name]

    @staticmethod
    def stem(record):
        return Path(record["name"]).stem

    def truth(self, record):
        """Flat pixel indices of each annotated instance, per annotator view."""
        return {
            view: [
                np.flatnonzero(decode_annotation(a))
                for a in sorted(self.annotations[view], key=lambda a: str(a["id"]))
            ]
            for view in record["image_ids"]
        }

    def _read(self, folder, record):
        path = self.root / "prepared" / folder / f"{self.stem(record)}.png"
        pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if pixels is None or pixels.shape != IMAGE_SHAPE:
            raise ValueError(f"Missing or invalid prepared {folder} image: {path}")
        return pixels

    def image(self, record):
        return self._read("images", record)

    def candidate(self, record):
        return self._read("candidates", record) > 0

    def disk(self, record):
        path = self.root / "prepared" / "metadata" / f"{self.stem(record)}.json"
        disk = json.loads(path.read_text(encoding="utf-8"))["disk"]
        return float(disk["cx"]), float(disk["cy"]), float(disk["radius"])


def read_probability(path):
    """Probability map saved as a 16-bit PNG scaled to 0-65535."""
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.dtype != np.uint16 or pixels.shape != IMAGE_SHAPE:
        raise ValueError(f"Missing or invalid 16-bit probability map: {path}")
    return pixels.astype(np.float32) / 65535


def write_probability(path, probability):
    pixels = np.rint(np.clip(probability, 0, 1) * 65535).astype(np.uint16)
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.png")
    if not cv2.imwrite(str(temporary), pixels):
        raise OSError(f"Could not write {temporary}")
    temporary.replace(path)


# --------------------------------------------------------------------------------------
# Instances, matching and features


def group_components(mask, merge_px=0, distance=None):
    """Label 8-connected components; with merge_px > 0, components within reach join.

    Pixels are never added or removed: grouping only decides which foreground pixels
    share a label. Two pieces join when the background gap between them is at most
    about 2 * merge_px. ``distance`` may pass a precomputed Euclidean distance to the
    nearest foreground pixel, shared across merge distances. Returns (labels, n, pieces),
    where pieces[k] is the number of 8-connected pieces in instance k + 1.
    """
    mask = np.asarray(mask).astype(np.uint8)
    pieces_count, pieces = cv2.connectedComponents(mask, connectivity=8)
    if not merge_px:
        return pieces.astype(np.int32), pieces_count - 1, np.ones(pieces_count - 1, int)
    if distance is None:
        distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    n, grown = cv2.connectedComponents(
        (distance <= merge_px).astype(np.uint8), connectivity=8
    )
    labels = (grown * mask).astype(np.int32)
    # Renumber groups that contain foreground; dilation alone never creates one.
    used = np.flatnonzero(np.bincount(labels.ravel(), minlength=n)[1:]) + 1
    remap = np.zeros(n, np.int32)
    remap[used] = np.arange(1, len(used) + 1)
    labels = remap[labels]
    foreground = np.flatnonzero(mask)
    pairs = np.unique(
        labels.ravel()[foreground].astype(np.int64) * pieces_count
        + pieces.ravel()[foreground]
    )
    counts = np.bincount(pairs // pieces_count, minlength=len(used) + 1)[1:]
    return labels, len(used), counts


def match_flags(flat_labels, n, instances, areas=None):
    """Match one annotator's filaments to components.

    Returns (component_iou, gt_matched): the IoU of each component's match (0 when
    unmatched) and whether each annotated filament was matched. ``areas`` may pass the
    component pixel counts, which are otherwise counted over the whole image.
    """
    component_iou, gt_matched = np.zeros(n), np.zeros(len(instances), bool)
    if n == 0 or not instances:
        return component_iou, gt_matched
    if areas is None:
        areas = np.bincount(flat_labels, minlength=n + 1)[1:]
    iou = np.zeros((len(instances), n))
    for k, pixels in enumerate(instances):
        inter = np.bincount(flat_labels[pixels], minlength=n + 1)[1:]
        iou[k] = inter / (len(pixels) + areas - inter)
    for g, p, value in match_instances(iou):
        component_iou[p], gt_matched[g] = value, True
    return component_iou, gt_matched


def component_matches(flat_labels, n, instances, areas=None):
    """IoU of each component's match with one annotator (0 when unmatched)."""
    return match_flags(flat_labels, n, instances, areas)[0]


def component_features(labels, n, pieces, probability, image, background, candidate, disk):
    """One row of FEATURES per component, computed from its foreground pixels only."""
    flat = labels.ravel()
    index = np.flatnonzero(flat)
    lab = flat[index] - 1
    if n == 0:
        return pd.DataFrame(columns=FEATURES, dtype=float)
    order = np.argsort(lab, kind="stable")
    index, lab = index[order], lab[order]
    starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
    width = IMAGE_SHAPE[1]
    y, x = (index // width).astype(np.float64), (index % width).astype(np.float64)
    p = probability.ravel()[index].astype(np.float64)
    intensity = image.ravel()[index].astype(np.float64)
    local = background.ravel()[index].astype(np.float64)
    cand = candidate.ravel()[index].astype(np.float64)

    def total(values):
        return np.bincount(lab, weights=values, minlength=n)

    area = np.bincount(lab, minlength=n).astype(np.float64)
    mean_x, mean_y = total(x) / area, total(y) / area
    var_x = np.maximum(total(x * x) / area - mean_x**2, 0)
    var_y = np.maximum(total(y * y) / area - mean_y**2, 0)
    cov = total(x * y) / area - mean_x * mean_y
    spread = np.sqrt(((var_x - var_y) / 2) ** 2 + cov**2)
    major = 4 * np.sqrt(np.maximum((var_x + var_y) / 2 + spread, 0))
    minor = 4 * np.sqrt(np.maximum((var_x + var_y) / 2 - spread, 0))
    bbox_w = np.maximum.reduceat(x, starts) - np.minimum.reduceat(x, starts) + 1
    bbox_h = np.maximum.reduceat(y, starts) - np.minimum.reduceat(y, starts) + 1
    prob_mean = total(p) / area
    intensity_mean = total(intensity) / area
    cx, cy, radius = disk
    pixel_radius = np.hypot(x - cx, y - cy) / radius
    return pd.DataFrame(
        {
            "log_area": np.log(area),
            "bbox_width": bbox_w,
            "bbox_height": bbox_h,
            "extent": area / (bbox_w * bbox_h),
            "major_axis": major,
            "minor_axis": minor,
            "elongation": major / (minor + 1),
            "fill": area / (math.pi / 4 * (major + 1) * (minor + 1)),
            "pieces": pieces.astype(np.float64),
            "prob_mean": prob_mean,
            "prob_std": np.sqrt(np.maximum(total(p * p) / area - prob_mean**2, 0)),
            "prob_max": np.maximum.reduceat(p, starts),
            "prob_min": np.minimum.reduceat(p, starts),
            "prob_high_fraction": total((p >= 0.8).astype(np.float64)) / area,
            "intensity_mean": intensity_mean,
            "intensity_std": np.sqrt(
                np.maximum(total(intensity**2) / area - intensity_mean**2, 0)
            ),
            # Filaments are darker than their surroundings, so positive means darker.
            "contrast": total(local) / area - intensity_mean,
            "candidate_fraction": total(cand) / area,
            "radial_centroid": np.hypot(mean_x - cx, mean_y - cy) / radius,
            "radial_outer": np.maximum.reduceat(pixel_radius, starts),
            "image_instances": np.full(n, float(n)),
            "image_foreground": np.full(n, area.sum() / flat.size),
        }
    )


def local_background(image):
    return cv2.blur(image.astype(np.float32), (BACKGROUND_KERNEL, BACKGROUND_KERNEL))


# --------------------------------------------------------------------------------------
# Per-image tables for tuning


def image_component_tables(data, record, probability, thresholds, merges):
    """Component features and per-annotator matches for every (threshold, merge).

    Returns (components, annotators): components has one row per component with
    FEATURES, area, and match_<k> IoU columns for each annotator k; annotators lists
    each annotator's instance count. Components below FLOOR_AREA are not stored, but
    count as false positives only when min_area < FLOOR_AREA, which tuning never uses.
    """
    truth = data.truth(record)
    image = data.image(record)
    background = local_background(image)
    candidate = data.candidate(record)
    disk = data.disk(record)
    views = list(truth)
    tables = []
    for threshold in thresholds:
        mask = (probability >= threshold).astype(np.uint8)
        distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        for merge in merges:
            labels, n, pieces = group_components(mask, merge, distance)
            flat = labels.ravel()
            table = component_features(
                labels, n, pieces, probability, image, background, candidate, disk
            )
            areas = np.bincount(flat, minlength=n + 1)[1:]
            table["area"] = areas
            for k, view in enumerate(views):
                table[f"match_{k}"] = component_matches(flat, n, truth[view], areas)
            table["threshold"], table["merge"] = threshold, merge
            tables.append(table[table.area >= FLOOR_AREA])
    components = pd.concat(tables, ignore_index=True)
    components["image"] = record["name"]
    components["group"] = record["group"]
    components["annotators"] = len(views)
    return components, [len(truth[v]) for v in views]


def build_tables(data, records, probability_path, thresholds, merges, workers=8, log=print):
    """Run image_component_tables over records in parallel; returns (components, truth_counts)."""
    cv2.setNumThreads(1)
    started = time.perf_counter()

    def one(item):
        i, record = item
        probability = read_probability(probability_path(record))
        result = image_component_tables(data, record, probability, thresholds, merges)
        if (i + 1) % 50 == 0 or i + 1 == len(records):
            log(f"  {i + 1}/{len(records)} images ({time.perf_counter() - started:.0f}s)")
        return record["name"], result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, enumerate(records)))
    components = pd.concat([r[1][0] for r in results], ignore_index=True)
    truth_counts = {name: counts for name, (_, counts) in results}
    return components, truth_counts


def fast_grid(components, truth_counts, min_areas):
    """Image-mean PQ for every (threshold, merge, min_area), vectorized over images."""
    names = list(truth_counts)
    image_index = {name: i for i, name in enumerate(names)}
    max_views = max(len(c) for c in truth_counts.values())
    gt = np.zeros((len(names), max_views))
    present = np.zeros((len(names), max_views), bool)
    for name, counts in truth_counts.items():
        gt[image_index[name], : len(counts)] = counts
        present[image_index[name], : len(counts)] = True
    rows = []
    for (threshold, merge), table in components.groupby(["threshold", "merge"]):
        idx = table.image.map(image_index).to_numpy()
        for min_area in min_areas:
            keep = table.area.to_numpy() >= min_area
            rows.append(
                {
                    "threshold": threshold,
                    "merge": merge,
                    "min_area": min_area,
                    **_vector_scores(table, idx, keep, gt, present, len(names)),
                }
            )
    return pd.DataFrame(rows)


def _vector_scores(table, idx, keep, gt, present, n_images):
    count = np.bincount(idx[keep], minlength=n_images)
    pq = np.zeros(gt.shape)
    sq = np.zeros(gt.shape)
    rq = np.zeros(gt.shape)
    for k in range(gt.shape[1]):
        column = f"match_{k}"
        if column not in table:
            continue
        iou = np.nan_to_num(table[column].to_numpy())
        hit = keep & (iou > 0)
        tp = np.bincount(idx[hit], minlength=n_images)
        sum_iou = np.bincount(idx[hit], weights=iou[hit], minlength=n_images)
        fp, fn = count - tp, gt[:, k] - tp
        denominator = tp + 0.5 * (fp + fn)
        with np.errstate(invalid="ignore", divide="ignore"):
            pq[:, k] = np.where(denominator > 0, sum_iou / denominator, 0)
            rq[:, k] = np.where(denominator > 0, tp / denominator, 0)
            sq[:, k] = np.where(tp > 0, sum_iou / np.maximum(tp, 1), 0)
    views = present.sum(1)
    return {
        name: float(((values * present).sum(1) / views).mean())
        for name, values in (("pq", pq), ("sq", sq), ("rq", rq))
    }


# --------------------------------------------------------------------------------------
# False-detection filter


def match_rate(table):
    """Fraction of the image's annotators whose filament matches each component."""
    columns = [c for c in table.columns if c.startswith("match_")]
    hits = (table[columns].fillna(0).to_numpy() > 0).sum(1)
    return hits / table.annotators.to_numpy()


def make_classifier(seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def fit_classifier(table, seed=42):
    """Each component appears once per annotator, weighted so every image counts its
    components once; the label says whether that annotator's filament matches it."""
    columns = [c for c in table.columns if c.startswith("match_")]
    x, y, w = [], [], []
    for k, column in enumerate(columns):
        rows = table[table[column].notna()]
        x.append(rows[list(FEATURES)].to_numpy())
        y.append((rows[column].to_numpy() > 0).astype(int))
        w.append(1.0 / rows.annotators.to_numpy())
    model = make_classifier(seed)
    model.fit(np.concatenate(x), np.concatenate(y), sample_weight=np.concatenate(w))
    return model


def out_of_fold_scores(table, folds=5, seed=42):
    """Match probabilities for training components from models that never saw their date."""
    from sklearn.model_selection import GroupKFold

    scores = np.zeros(len(table))
    for fit_rows, held_rows in GroupKFold(n_splits=folds).split(table, groups=table.group):
        model = fit_classifier(table.iloc[fit_rows], seed)
        scores[held_rows] = model.predict_proba(table.iloc[held_rows][list(FEATURES)].to_numpy())[:, 1]
    return scores


def tune(components, truth_counts, min_areas, keep_cutoffs, top_settings=4, log=print):
    """Select post-processing on the training images, then the filter on top of it."""
    if min(min_areas) < FLOOR_AREA:
        raise ValueError(f"Minimum areas below {FLOOR_AREA} px are not stored during tuning.")
    grid = fast_grid(components, truth_counts, min_areas)
    post = grid.sort_values(["pq", "threshold"], ascending=[False, False]).iloc[0].to_dict()
    log(
        f"Post-processing: cutoff {post['threshold']:g}, merge {post['merge']:g} px, "
        f"min area {post['min_area']:g}: training PQ {post['pq']:.4f}"
    )
    best_by_setting = (
        grid.sort_values("pq", ascending=False)
        .drop_duplicates(["threshold", "merge"])
        .head(top_settings)
    )
    candidates = []
    names = list(truth_counts)
    image_index = {name: i for i, name in enumerate(names)}
    gt = np.zeros((len(names), max(len(c) for c in truth_counts.values())))
    present = np.zeros(gt.shape, bool)
    for name, counts in truth_counts.items():
        gt[image_index[name], : len(counts)] = counts
        present[image_index[name], : len(counts)] = True
    for setting in best_by_setting.itertuples():
        table = components[
            (components["threshold"] == setting.threshold) & (components["merge"] == setting.merge)
        ].reset_index(drop=True)
        oof = out_of_fold_scores(table)
        idx = table.image.map(image_index).to_numpy()
        for min_area in min_areas:
            for cutoff in keep_cutoffs:
                keep = (table.area.to_numpy() >= min_area) & (oof >= cutoff)
                candidates.append(
                    {
                        "threshold": setting.threshold,
                        "merge": setting.merge,
                        "min_area": min_area,
                        "keep_cutoff": cutoff,
                        **_vector_scores(table, idx, keep, gt, present, len(names)),
                    }
                )
        log(f"  filter cross-validated for cutoff {setting.threshold:g}, merge {setting.merge:g}")
    filtered = pd.DataFrame(candidates)
    chosen = filtered.sort_values(["pq", "keep_cutoff"], ascending=[False, True]).iloc[0].to_dict()
    log(
        f"Filter: cutoff {chosen['threshold']:g}, merge {chosen['merge']:g} px, min area "
        f"{chosen['min_area']:g}, keep if match probability >= {chosen['keep_cutoff']:.2f}: "
        f"out-of-fold training PQ {chosen['pq']:.4f}"
    )
    table = components[
        (components["threshold"] == chosen["threshold"]) & (components["merge"] == chosen["merge"])
    ]
    model = fit_classifier(table)
    return {"grid": grid, "post": post, "filter_grid": filtered, "filter": chosen, "model": model}


# --------------------------------------------------------------------------------------
# Exact evaluation on held-out images


def predict_instances(data, record, probability, threshold, merge, min_area, model=None, keep_cutoff=None):
    """Final instance labels for one image under a post-processing (and filter) setting."""
    mask = (probability >= threshold).astype(np.uint8)
    labels, n, pieces = group_components(mask, merge)
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n + 1)[1:]
    keep = area >= max(min_area, 1)
    if model is not None and n:
        image = data.image(record)
        table = component_features(
            labels, n, pieces, probability, image, local_background(image),
            data.candidate(record), data.disk(record),
        )
        keep &= model.predict_proba(table[list(FEATURES)].to_numpy())[:, 1] >= keep_cutoff
    remap = np.zeros(n + 1, np.int32)
    remap[1:][keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[labels], int(keep.sum())


def score_labels(labels, n, truth):
    """Per-annotator scores with the reference Hungarian matching and pixel counts."""
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=n + 1)[1:]
    predicted = int(areas.sum())
    rows = []
    for view, instances in truth.items():
        matches = []
        if n and instances:
            iou = np.zeros((len(instances), n))
            for k, pixels in enumerate(instances):
                inter = np.bincount(flat[pixels], minlength=n + 1)[1:]
                iou[k] = inter / (len(pixels) + areas - inter)
            matches = match_instances(iou)
        tp = len(matches)
        union = np.unique(np.concatenate(instances)) if instances else np.empty(0, np.int64)
        pixel_tp = int(np.count_nonzero(flat[union]))
        pixel_fp, pixel_fn = predicted - pixel_tp, len(union) - pixel_tp
        dice_denominator = 2 * pixel_tp + pixel_fp + pixel_fn
        rows.append(
            {
                "annotator": view,
                "gt_instances": len(instances),
                "pred_instances": n,
                "instance_tp": tp,
                "instance_fp": n - tp,
                "instance_fn": len(instances) - tp,
                **instance_scores(tp, n - tp, len(instances) - tp, sum(v for *_, v in matches)),
                "pixel_dice": 2 * pixel_tp / dice_denominator if dice_denominator else 1.0,
            }
        )
    return rows


def evaluate(data, records, probability_path, methods, workers=8):
    """Score each named method {name: settings dict} on records; per-annotator rows."""
    cv2.setNumThreads(1)

    def one(record):
        probability = read_probability(probability_path(record))
        truth = data.truth(record)
        rows = []
        for method, settings in methods.items():
            labels, n = predict_instances(data, record, probability, **settings)
            for row in score_labels(labels, n, truth):
                rows.append({"method": method, "image": record["name"], **row})
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame([row for rows in pool.map(one, records) for row in rows])


def summarize(per_annotator):
    """Average over annotators within each image, then over images."""
    per_image = per_annotator.groupby(["method", "image"])[list(SCORE_COLUMNS)].mean()
    summary = per_image.groupby("method").mean()
    counts = per_annotator.groupby("method")[["instance_tp", "instance_fp", "instance_fn"]].sum()
    return summary.join(counts)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# U-Net inference (architecture copied from solar-filament-unet-one-channel-ablation.ipynb)


def build_unet(base_channels, signed_head):
    """ThreeLevelUNet with the ablation notebook's layer names, GroupNorm groups and head."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class DoubleConv(nn.Module):
        def __init__(self, channels_in, channels_out, final_activation=True):
            super().__init__()
            groups = math.gcd(4, channels_out)
            layers = [
                nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
                nn.GroupNorm(groups, channels_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
                nn.GroupNorm(groups, channels_out),
                nn.ReLU(inplace=True),
            ]
            self.layers = nn.Sequential(*(layers if final_activation else layers[:-1]))

        def forward(self, x):
            return self.layers(x)

    class ThreeLevelUNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = base_channels
            self.encoder1, self.encoder2, self.encoder3 = (
                DoubleConv(1, c), DoubleConv(c, 2 * c), DoubleConv(2 * c, 4 * c)
            )
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = DoubleConv(4 * c, 8 * c)
            self.decoder3, self.decoder2, self.decoder1 = (
                DoubleConv(12 * c, 4 * c),
                DoubleConv(6 * c, 2 * c),
                DoubleConv(3 * c, c, final_activation=not signed_head),
            )
            self.head = nn.Conv2d(c, 1, 1)

        def forward(self, x):
            def up(z, skip):
                size = skip.shape[-2:]
                return torch.cat([F.interpolate(z, size=size, mode="bilinear", align_corners=False), skip], 1)

            e1 = self.encoder1(x)
            e2 = self.encoder2(self.pool(e1))
            e3 = self.encoder3(self.pool(e2))
            z = self.bottleneck(self.pool(e3))
            z = self.decoder3(up(z, e3))
            z = self.decoder2(up(z, e2))
            z = self.decoder1(up(z, e1))
            return self.head(z)

    return ThreeLevelUNet()


def predict_probabilities(checkpoint_path, data, records, out_dir, batch_size=4, log=print):
    """Write a 16-bit probability PNG per record; reuse files made by the same checkpoint."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = file_sha256(checkpoint_path)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if manifest.get("checkpoint_sha256") != checkpoint_hash:
        manifest = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash, "images": []}
    done = set(manifest["images"])
    todo = [r for r in records if r["name"] not in done or not (out_dir / f"{data.stem(r)}.png").is_file()]
    log(f"{len(records) - len(todo)} probability maps reused, {len(todo)} to predict")
    if not todo:
        return checkpoint_hash
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    model = build_unet(int(state["base_channels"]), bool(state.get("signed_head", False)))
    model.load_state_dict(state["model"])
    model = model.to(device, memory_format=torch.channels_last).eval()
    started = time.perf_counter()
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        # Read one batch ahead and keep at most one batch of writes in flight, so memory
        # stays at a few batches whatever the relative speed of disk and GPU.
        reading = [pool.submit(data.image, r) for r in batches[0]]
        writing = []
        for b, batch in enumerate(batches):
            images = [future.result() for future in reading]
            if b + 1 < len(batches):
                reading = [pool.submit(data.image, r) for r in batches[b + 1]]
            x = torch.from_numpy(np.stack(images)[:, None]).to(device).float().div_(255)
            x = x.contiguous(memory_format=torch.channels_last)
            # Same mixed precision as the training notebook's validation pass.
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                probability = model(x).sigmoid().float()[:, 0].cpu().numpy()
            for future in writing:
                future.result()
            writing = [
                pool.submit(write_probability, out_dir / f"{data.stem(r)}.png", p)
                for r, p in zip(batch, probability)
            ]
            done_count = (b + 1) * batch_size
            if done_count % 100 < batch_size or b + 1 == len(batches):
                log(f"  {min(done_count, len(todo))}/{len(todo)} images ({time.perf_counter() - started:.0f}s)")
        for future in writing:
            future.result()
    manifest["images"] = sorted(done | {r["name"] for r in todo})
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return checkpoint_hash


# --------------------------------------------------------------------------------------
# Drawing predictions

STATUS_COLORS = {
    "matched": (60, 200, 90),
    "false": (255, 80, 80),
    "removed": (150, 160, 180),
    "missed": (255, 210, 0),
}


def busiest_window(weight, size, stride=64):
    """Top-left (y, x) of the size x size window holding the most weight."""
    total = cv2.integral(weight.astype(np.float64))
    best, corner = -1.0, (0, 0)
    for y in range(0, weight.shape[0] - size + 1, stride):
        for x in range(0, weight.shape[1] - size + 1, stride):
            value = total[y + size, x + size] - total[y, x + size] - total[y + size, x] + total[y, x]
            if value > best:
                best, corner = value, (y, x)
    return corner


def overlay(image, labels, n, instances, window, removed=None, alpha=0.6):
    """RGB crop of one prediction scored against one annotator.

    Matched instances are green and false detections red; instances removed by the
    filter (``removed``, a boolean mask) are gray. Each predicted instance gets a box in
    its colour, so pieces joined into one instance share a box. Annotated filaments that
    no prediction matched are outlined in yellow.
    """
    from scipy import ndimage

    y0, x0, size = window
    crop = (slice(y0, y0 + size), slice(x0, x0 + size))
    component_iou, gt_matched = match_flags(labels.ravel(), n, instances)
    status = np.zeros(n + 1, np.uint8)  # 0 background, 1 matched, 2 false
    status[1:] = np.where(component_iou > 0, 1, 2)
    part = labels[crop]
    rgb = np.repeat((image[crop].astype(np.float32) * 0.8)[..., None], 3, axis=2)
    fills = [(status[part] == 1, "matched"), (status[part] == 2, "false")]
    if removed is not None:
        fills.append((removed[crop], "removed"))
    for mask, name in fills:
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(STATUS_COLORS[name], np.float32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    for k, box in enumerate(ndimage.find_objects(part), start=1):
        if box is None:
            continue
        colour = STATUS_COLORS["matched" if status[k] == 1 else "false"]
        cv2.rectangle(rgb, (box[1].start - 3, box[0].start - 3), (box[1].stop + 2, box[0].stop + 2), colour, 2)
    for pixels, matched in zip(instances, gt_matched):
        if matched:
            continue
        mask = np.zeros(IMAGE_SHAPE, np.uint8)
        mask.ravel()[pixels] = 1
        contours, _ = cv2.findContours(np.ascontiguousarray(mask[crop]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, STATUS_COLORS["missed"], 2)
    return rgb


def annotation_view(image, instances, window):
    """RGB crop with each annotated filament filled in its own colour."""
    y0, x0, size = window
    crop = (slice(y0, y0 + size), slice(x0, x0 + size))
    rgb = np.repeat((image[crop].astype(np.float32) * 0.8)[..., None], 3, axis=2)
    palette = np.array([(255, 210, 0), (0, 200, 255), (255, 120, 200), (140, 255, 120), (255, 150, 60)], np.float32)
    for k, pixels in enumerate(instances):
        mask = np.zeros(IMAGE_SHAPE, bool)
        mask.ravel()[pixels] = True
        mask = mask[crop]
        rgb[mask] = 0.4 * rgb[mask] + 0.6 * palette[k % len(palette)]
    return np.clip(rgb, 0, 255).astype(np.uint8)
