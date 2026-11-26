"""Native-resolution, no-bilateral experiment, embedded in the companion notebook.

The notebook first embeds the reference evaluation helpers. This file supplies the
new experiment, reporting and gallery code; it never runs parameter selection.
"""

import base64
from io import BytesIO
from urllib.parse import quote
from functools import lru_cache

METHODS = ("original", "before", "after")
METHOD_LABELS = {
    "original": "Original preprocessing candidates",
    "before": "Best filters, before final conditions",
    "after": "Best filters + all final conditions",
}
METHOD_COLORS = {"original": "#969da6", "before": "#e6a23c", "after": "#167c8e"}
SCORES = ["pq", "sq", "rq", "instance_precision", "instance_recall",
          "pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall"]
COUNTS = ["gt_instances", "pred_instances", "instance_tp", "instance_fp", "instance_fn",
          "sum_matched_iou", "pixel_tp", "pixel_fp", "pixel_fn", "pixel_tn"]
CONFUSION_COLORS = {"TP": [50, 220, 80], "FP": [70, 140, 255],
                    "TN": [22, 22, 28], "FN": [255, 80, 80]}


def combined_conditions(mask, disk, minimum_area, maximum_area, maximum_span,
                        minimum_edge_width=8.0, edge_radius_fraction=0.02):
    """Test all rules on the same whole 8-connected components, simultaneously.

    Areas and spans include every pixel of a component BEFORE any rejection.
    A single unsafe pixel rejects the whole component; clipping cannot rescue it.
    Bounds on area/span are inclusive. The safe-radius boundary is exclusive.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a 2-D binary mask.")
    values = (minimum_area, maximum_area, maximum_span)
    if any(isinstance(v, (bool, np.bool_)) or not np.isfinite(v) or int(v) != v for v in values):
        raise ValueError("Size conditions require whole pixel values.")
    if not 1 <= minimum_area <= maximum_area or maximum_span < 1:
        raise ValueError("Require positive size bounds with minimum <= maximum.")
    edge_cfg = {"minimum_edge_width_px": minimum_edge_width,
                "edge_width_radius_fraction": edge_radius_fraction, "connectivity": 8,
                "removal_mode": "whole_component_touching_or_outside_safe_radius"}
    safe, band, geometry = radius_edge_geometry(mask.shape, disk, edge_cfg)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    spans = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    small, large, wide = areas < minimum_area, areas > maximum_area, spans > maximum_span
    unsafe = np.zeros(count, bool)
    unsafe[np.unique(labels[(labels > 0) & ~safe])] = True
    keep = ~(small | large | wide | unsafe)
    keep[0] = False
    retained = keep[labels]
    removed = mask.astype(bool) & ~retained
    # Renumber retained components without running another connected-components pass.
    remap = np.zeros(count, np.int32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    after_labels = remap[labels]
    assert not np.any(retained & ~safe)
    assert np.all(areas[keep] >= minimum_area) and np.all(areas[keep] <= maximum_area)
    assert np.all(spans[keep] <= maximum_span)
    audit = {**geometry, "minimum_area_px": int(minimum_area),
             "maximum_area_px": int(maximum_area), "maximum_bbox_span_px": int(maximum_span),
             "components_before": count - 1, "components_after": int(keep.sum()),
             "components_removed": count - 1 - int(keep.sum()),
             "undersized": int(small[1:].sum()), "oversized": int(large[1:].sum()),
             "excessive_span": int(wide[1:].sum()), "touching_edge_or_outside": int(unsafe[1:].sum()),
             "pixels_before": int(mask.sum()), "pixels_after": int(retained.sum()),
             "pixels_removed": int(removed.sum()), "remaining_unsafe_pixels": 0,
             "reason_counts_overlap": True}
    return retained, labels, after_labels, removed, safe, band, audit


def experiment_png(path, array, rgb=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = cv2.cvtColor(array, cv2.COLOR_RGB2BGR) if rgb else array
    if not cv2.imwrite(str(path), output, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError(f"Could not write {path}")


def experiment_confusion(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("Prediction and truth must have the same 2-D shape.")
    rgb = np.empty((*truth.shape, 3), np.uint8)
    states = {"TP": pred & truth, "FP": pred & ~truth,
              "TN": ~pred & ~truth, "FN": ~pred & truth}
    for key, state in states.items():
        rgb[state] = CONFUSION_COLORS[key]
    return rgb, {key: int(state.sum()) for key, state in states.items()}


def experiment_labels_rgb(labels):
    ids = np.arange(int(labels.max()) + 1)
    lut = np.rint(plt.get_cmap("hsv")((ids * 0.61803398875) % 1)[:, :3] * 255).astype(np.uint8)
    lut[0] = 0
    return lut[labels]


class PostfilterExperiment:
    def __init__(self, dataset=None, cache=None, output=None, workers=6):
        roots = [Path.cwd().resolve(), *Path.cwd().resolve().parents]
        annotation_name = "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
        candidates = [p for b in roots for p in (b, b / "MAGFilo_1.0_Kaggle_2026")]
        candidates += [p.parent.parent for p in Path("/kaggle/input").rglob(annotation_name)] if Path("/kaggle/input").exists() else []
        self.data = Path(dataset) if dataset else next((p for p in candidates if (p / "train" / annotation_name).is_file()), None)
        caches = [b / "Final/processed_images/solar_preprocessed" for b in roots]
        caches += [Path("/kaggle/working/solar_preprocessed")]
        self.cache = Path(cache) if cache else next((p for p in caches if (p / "split_manifest.json").is_file()), None)
        if self.data is None or self.cache is None:
            raise FileNotFoundError("Set DATASET_OVERRIDE and CACHE_OVERRIDE to the dataset and full preprocessing cache.")
        self.out = Path(output) if output else self.cache / "postfilter_all_707"
        self.workers = max(1, int(workers))
        for name in ("checkpoints", "native_before", "native_after", "assets", "graphs", "gallery"):
            (self.out / name).mkdir(parents=True, exist_ok=True)
        self.annotation_path = self.data / "train" / annotation_name
        self.annotation_hash = seg_sha256(self.annotation_path)
        self.manifest = seg_read_json(self.cache / "split_manifest.json")
        self.records = sorted((r for r in self.manifest["records"] if r["source_split"] == "train"), key=lambda r: r["name"])
        self.record_map = {r["source"]: r for r in self.records}
        self.coco = seg_read_json(self.annotation_path)
        self.images = {r["id"]: r for r in self.coco["images"]}
        self.annotations = defaultdict(list)
        for ann in self.coco["annotations"]:
            self.annotations[ann["image_id"]].append(ann)
        # Section 16 is explicitly the best setting BEFORE any bilateral experiment.
        best_clahe = seg_read_json(self.cache / "preview/clahe_sweep/best_variant.json")
        self.cfg = copy.deepcopy(best_clahe["fixed_config"])
        self.cfg["clahe_clip_limit"] = best_clahe["clip_limit"]
        self.cfg["clahe_grid"] = best_clahe["tile_grid"]
        self.cfg["post_clahe_normalization_percentiles"] = best_clahe["fixed_post_clahe_normalization"]["percentiles"]
        self.cfg["signed_laplacian_variant"] = copy.deepcopy(best_clahe["fixed_laplacian"])
        self.cfg["annotation_area_filter"] = copy.deepcopy(best_clahe["size_bounds"])
        self.cfg["radius_edge_filter"] = copy.deepcopy(best_clahe["radius_filter"])
        self.baseline_cfg = seg_read_json(self.cache / "preprocessing_config.json")
        self.previous = self.cache / "evaluation_707"
        previous_cfg = seg_read_json(self.previous / "evaluation_config.json")
        self.previous_signature = previous_cfg["run_signature"]
        previous_best = previous_cfg["best_variant"]
        if previous_best["id"] != "none":
            raise ValueError("The previous comparison must be the no-bilateral retained pipeline.")
        # Require exact equivalence of all settings that influence prediction.
        compare_keys = ["clahe_clip_limit", "clahe_grid", "normalization_percentiles",
                        "post_clahe_normalization_percentiles", "signed_laplacian_variant",
                        "annotation_area_filter", "radius_edge_filter", "closing_kernel",
                        "candidate_limb_margin_px", "threshold_intervals", "threshold_sigma_span", "threshold_edge"]
        for key in compare_keys:
            if self.cfg[key] != previous_best["fixed_config"][key]:
                raise ValueError(f"Pre-bilateral selected setting differs from prior final: {key}")
        for key, value in self.baseline_cfg["parameters"].items():
            if key.startswith(("hough_", "disk_", "radial_", "polynomial_")) or key == "median_kernel":
                if self.cfg[key] != value:
                    raise ValueError(f"Upstream float cache differs: {key}")
        ids = [v for r in self.records for v in r["image_ids"]]
        if not (len(self.records) == len(self.record_map) == 707 and len(ids) == len(set(ids)) == 1154
                and len(self.coco["annotations"]) == 8199 and set(ids) == set(self.images)):
            raise ValueError("Expected exactly 707 physical images, 1,154 views and 8,199 GT instances.")
        if self.annotation_hash != self.cfg["annotation_area_filter"]["annotation_sha256"]:
            raise ValueError("Annotation-derived bounds belong to a different annotation file.")
        if self.annotation_hash != self.baseline_cfg["annotation_sha256"] or self.annotation_hash != previous_cfg["annotation_sha256"]:
            raise ValueError("Reference caches use different annotations.")
        manifest_digest = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        if manifest_digest != self.cfg["annotation_area_filter"]["split_manifest_sha256"]:
            raise ValueError("Size bounds belong to a different frozen train/validation split.")
        self.config = {"version": "combined-postconditions-no-bilateral-v1", "parameters": self.cfg,
                       "bilateral_enabled": False, "annotation_sha256": self.annotation_hash,
                       "manifest_sha256": seg_sha256(self.cache / "split_manifest.json"),
                       "reference_signature": self.previous_signature,
                       "implementation_sha256": hashlib.sha256((__EXPERIMENT_SOURCE__ + __REFERENCE_SOURCE__).encode()).hexdigest(),
                       "conditions_order": "all image filters -> signed Laplacian threshold -> optional closing -> one simultaneous component test",
                       "before_definition": "all threshold components; no preliminary area rejection",
                       "matching": "IoU > 0.5, maximum-cardinality one-to-one then maximum summed IoU",
                       "weighting": "equal views within physical image, then equal images",
                       "ranking": "after image-mean PQ, after Dice, filename; no threshold tuning on 707",
                       "evaluation_scope": "all 707 labeled images; train and validation also reported separately"}
        self.signature = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        seg_write_json(self.out / "experiment_config.json", {**self.config, "run_signature": self.signature})
        self.inventory = pd.DataFrame([{"source": r["source"], "image": r["name"], "split": r["split"],
            "annotator_count": len(r["image_ids"]), "gt_instances": sum(len(self.annotations[v]) for v in r["image_ids"])} for r in self.records])
        self.inventory.to_csv(self.out / "image_inventory.csv", index=False)

    def branch(self, record):
        base = self.cache / record["split"]
        stem = Path(record["output_name"]).stem
        shape = tuple(record["coco_shape"])
        metadata = seg_read_json(base / "metadata" / f"{stem}.json")
        disk_mask = seg_load_binary(base / "disk_mask" / record["output_name"], shape)
        with np.load(base / "float_stages" / f"{stem}.npz", allow_pickle=False) as archive:
            corrected = archive["corrected"]
        if corrected.shape != shape or not np.isfinite(corrected).all():
            raise ValueError("Invalid native float cache.")
        clahe_input, _ = prepare_fixed_clahe_input(corrected, disk_mask, self.cfg["normalization_percentiles"])
        clahe = apply_clahe_setting(clahe_input, disk_mask,
            {"clip_limit": self.cfg["clahe_clip_limit"], "tile_grid": self.cfg["clahe_grid"]})
        enhanced, _ = normalized_enhanced_from_clahe(clahe, disk_mask, self.cfg["post_clahe_normalization_percentiles"])
        kernel = np.asarray(self.cfg["signed_laplacian_variant"]["effective_kernel"], np.float32)
        laplacian, eligible, raw, thresholds = adaptive_candidates_with_signed_kernel(enhanced, disk_mask, self.cfg, kernel)
        # Deliberately no filter_components call: every size condition is last.
        before = conservative_closing(raw, eligible, self.cfg)
        b, e = self.cfg["annotation_area_filter"], self.cfg["radius_edge_filter"]
        after, before_labels, after_labels, removed, safe, band, audit = combined_conditions(
            before, metadata["disk"], b["minimum_candidate_area_px"], b["maximum_candidate_area_px"],
            b["maximum_candidate_bbox_span_px"], e["minimum_edge_width_px"], e["edge_width_radius_fraction"])
        return {"before": before, "after": after, "before_labels": before_labels, "after_labels": after_labels,
                "removed": removed, "safe": safe, "band": band, "audit": audit, "metadata": metadata,
                "disk_mask": disk_mask, "corrected": corrected, "clahe": clahe, "enhanced": enhanced,
                "laplacian": laplacian, "thresholds": thresholds}

    def fingerprint(self, record):
        base, name = self.cache / record["split"], record["output_name"]
        stem = Path(name).stem
        paths = [self.data / record["source"], base / "candidates" / name,
                 base / "disk_mask" / name, base / "float_stages" / f"{stem}.npz",
                 base / "metadata" / f"{stem}.json", self.previous / "native_final" / name,
                 self.previous / "checkpoints" / f"{stem}.json"]
        return [{"path": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths]

    def process(self, record):
        start = time.perf_counter()
        stem, name, shape = Path(record["output_name"]).stem, record["output_name"], tuple(record["coco_shape"])
        checkpoint_path = self.out / "checkpoints" / f"{stem}.json"
        fingerprint = self.fingerprint(record)
        if checkpoint_path.is_file():
            saved = seg_read_json(checkpoint_path)
            if (saved.get("run_signature") == self.signature and saved.get("fingerprint") == fingerprint
                    and all((self.out / p).is_file() for p in saved["output_files"])):
                return {"source": record["source"], "status": "cached", "seconds": time.perf_counter() - start}
        branch = self.branch(record)
        metadata = branch["metadata"]
        source_hash = seg_sha256(self.data / record["source"])
        if (metadata["source_sha256"] != source_hash or metadata["source"] != record["source"]
                or set(metadata["image_ids"]) != set(record["image_ids"])
                or metadata["pipeline_sha256"] != self.baseline_cfg["pipeline_sha256"]):
            raise ValueError("Baseline provenance check failed.")
        previous = seg_read_json(self.previous / "checkpoints" / f"{stem}.json")
        old_final = seg_load_binary(self.previous / "native_final" / name, shape)
        if (previous["run_signature"] != self.previous_signature or previous["source_sha256"] != source_hash
                or previous["final_mask_sha256"] != seg_sha256(self.previous / "native_final" / name)):
            raise ValueError("Previous evaluation provenance check failed.")
        # This is a required control: the previous notebook already reapplies the rules last.
        identical = np.array_equal(branch["after"], old_final)
        if not identical:
            raise AssertionError(f"Combined postconditions differ from prior final on {name}")
        original = seg_load_binary(self.cache / record["split"] / "candidates" / name, shape)
        labels = {"original": seg_candidates_to_instances(original)[0],
                  "before": branch["before_labels"], "after": branch["after_labels"]}
        folder = self.out / "assets" / stem
        files = []
        def save(path, array, rgb=False):
            experiment_png(path, array, rgb)
            files.append(path.relative_to(self.out).as_posix())
        for method in ("before", "after"):
            save(self.out / f"native_{method}" / name, branch[method].astype(np.uint8) * 255)
            save(folder / f"{method}_instances.png", experiment_labels_rgb(labels[method]), True)
        native_labels = self.out / "native_after" / f"{stem}_labels.npz"
        np.savez_compressed(native_labels, labels=labels["after"].astype(np.uint32))
        files.append(native_labels.relative_to(self.out).as_posix())
        removed_rgb = np.zeros((*shape, 3), np.uint8)
        removed_rgb[branch["removed"]] = [255, 80, 80]
        save(folder / "removed.png", removed_rgb, True)
        rows, removed_rows = [], []
        for view in record["image_ids"]:
            ir = self.images[view]
            if Path(ir["file_name"]).name != record["name"]:
                raise ValueError("Annotation view belongs to another image.")
            if (ir["height"], ir["width"]) != shape:
                raise ValueError("Annotation shape differs.")
            anns = sorted(self.annotations[view], key=lambda a: str(a["id"]))
            if any(a.get("iscrowd", 0) for a in anns):
                raise ValueError("Crowd GT needs explicit handling.")
            masks = [seg_decode_gt(a, shape) for a in anns]
            scored = {}
            for method in METHODS:
                result, _, _, truth = seg_evaluate(labels[method], masks)
                scored[method] = result
                rows.append({"source": record["source"], "image": record["name"], "split": record["split"],
                             "image_id": view, "annotator_count": len(record["image_ids"]), "method": method, **result})
                if method in ("before", "after"):
                    rgb, counts = experiment_confusion(labels[method] > 0, truth)
                    assert all(counts[k] == result["pixel_" + k.lower()] for k in counts)
                    save(folder / f"{view}_{method}_error.png", rgb, True)
            save(folder / f"{view}_mask.png", truth.astype(np.uint8) * 255)
            reference = next(row for row in previous["metrics"] if row["method"] == "final" and row["image_id"] == view)
            assert all(np.isclose(scored["after"][key], reference[key] if reference[key] is not None else np.nan,
                                  equal_nan=True) for key in SCORES)
            removed_rows.append({"source": record["source"], "image_id": view, "split": record["split"],
                "annotator_count": len(record["image_ids"]),
                "true_filament_pixels_removed": int((branch["removed"] & truth).sum()),
                "false_foreground_pixels_removed": int((branch["removed"] & ~truth).sum()),
                "gt_pixels": int(truth.sum())})
        payload = {"run_signature": self.signature, "fingerprint": fingerprint, "source": record["source"],
                   "source_sha256": source_hash, "prior_final_identical": identical,
                   "before_mask_sha256": seg_sha256(self.out / "native_before" / name),
                   "after_mask_sha256": seg_sha256(self.out / "native_after" / name),
                   "audit": branch["audit"], "threshold": branch["thresholds"]["threshold"],
                   "metrics": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=15)),
                   "removed_vs_gt": removed_rows, "output_files": files, "seconds": time.perf_counter() - start}
        temporary = checkpoint_path.with_suffix(".tmp")
        seg_write_json(temporary, payload)
        temporary.replace(checkpoint_path)
        return {"source": record["source"], "status": "processed", "seconds": payload["seconds"]}

    def run(self):
        statuses, errors = [], []
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self.process, r): r for r in self.records}
            for future in as_completed(futures):
                record = futures[future]
                try:
                    statuses.append(future.result())
                except Exception as exc:
                    errors.append({"source": record["source"], "error": f"{type(exc).__name__}: {exc}"})
                done = len(statuses) + len(errors)
                if done % 25 == 0 or done == 707:
                    message = f"{done}/707 images | {len(errors)} errors | {time.perf_counter()-started:.0f} s"
                    print(message, flush=True)
                    with (self.out / "progress.log").open("a", encoding="utf-8") as log:
                        log.write(message + "\n")
        pd.DataFrame(statuses).to_csv(self.out / "execution_status.csv", index=False)
        seg_write_json(self.out / "errors.json", errors)
        if errors:
            raise RuntimeError(f"{len(errors)} images failed; see {self.out / 'errors.json'}")
        return self.summarize()

    def summarize(self):
        checkpoints = [seg_read_json(self.out / "checkpoints" / (Path(r["output_name"]).stem + ".json")) for r in self.records]
        assert all(c["run_signature"] == self.signature for c in checkpoints)
        self.metrics = pd.DataFrame([row for c in checkpoints for row in c["metrics"]])
        self.audit = pd.DataFrame([{"source": c["source"], "prior_final_identical": c["prior_final_identical"], **c["audit"]} for c in checkpoints])
        self.removed = pd.DataFrame([row for c in checkpoints for row in c["removed_vs_gt"]])
        assert len(self.metrics) == 3 * 1154 and self.metrics.source.nunique() == 707
        assert self.metrics.groupby(["method", "image_id"]).size().eq(1).all()
        assert self.metrics.groupby("method").gt_instances.sum().eq(8199).all()
        assert np.allclose(self.metrics.pq, self.metrics.sq * self.metrics.rq)
        assert self.audit.remaining_unsafe_pixels.eq(0).all() and self.audit.prior_final_identical.all()
        self.per_image = self.metrics.groupby(["method", "source", "image", "split", "annotator_count"], sort=False)[SCORES + COUNTS].mean().reset_index()
        ranges = self.metrics.groupby(["method", "source"]).pq.agg(pq_min="min", pq_max="max").reset_index()
        self.per_image = self.per_image.merge(ranges, on=["method", "source"], validate="one_to_one")
        def summary(groups):
            return self.per_image.groupby(groups).agg(images=("source", "nunique"), **{k: (k, "mean") for k in SCORES}).reset_index()
        self.overall = summary(["method"])
        self.by_split = summary(["split", "method"])
        self.by_cohort = summary(["annotator_count", "method"])
        self.split_cohort = summary(["split", "annotator_count", "method"])
        pooled = []
        for (split, method), frame in self.metrics.groupby(["split", "method"]):
            counts = {k: int(frame[k].sum()) for k in COUNTS if k != "sum_matched_iou"}
            pooled.append({"split": split, "method": method, "views": len(frame), **counts,
                **seg_instance_scores(counts["instance_tp"], counts["instance_fp"], counts["instance_fn"], float(frame.sum_matched_iou.sum())),
                **seg_pixel_scores(*(counts[k] for k in ("pixel_tp", "pixel_fp", "pixel_fn", "pixel_tn")))})
        self.pooled = pd.DataFrame(pooled)
        before = self.per_image[self.per_image.method == "before"].set_index("source")
        after = self.per_image[self.per_image.method == "after"].set_index("source")
        self.paired = after[["image", "split", "annotator_count"]].copy()
        for key in SCORES:
            self.paired[f"before_{key}"] = before[key]
            self.paired[f"after_{key}"] = after[key]
            self.paired[f"delta_{key}"] = after[key] - before[key]
        self.paired = self.paired.reset_index()
        ranked = self.per_image[self.per_image.method == "after"]
        self.best10 = ranked.sort_values(["pq", "pixel_dice", "image"], ascending=[False, False, True]).head(10)
        self.worst10 = ranked.sort_values(["pq", "pixel_dice", "image"], ascending=[True, True, True]).head(10)
        assert len(self.best10) == len(self.worst10) == 10 and not set(self.best10.source) & set(self.worst10.source)
        self.tables = {"metrics_per_annotator": self.metrics, "metrics_per_image": self.per_image,
            "summary_image_balanced": self.overall, "summary_by_split": self.by_split,
            "summary_by_annotator_count": self.by_cohort, "summary_by_split_and_annotator_count": self.split_cohort,
            "summary_pooled_views_by_split": self.pooled, "paired_before_after": self.paired,
            "component_rejection_audit": self.audit, "removed_pixels_vs_each_annotator": self.removed,
            "best10_after_pq": self.best10, "worst10_after_pq": self.worst10}
        for name, table in self.tables.items():
            table.to_csv(self.out / f"{name}.csv", index=False)
        return self.overall

    def charts(self):
        ordered = self.overall.set_index("method").loc[list(METHODS)]
        fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
        for ax, key in zip(axes.flat, ["pq", "sq", "rq", "pixel_iou", "pixel_dice", "pixel_recall"]):
            bars = ax.bar(["Original", "Before conditions", "All conditions"], ordered[key], color=[METHOD_COLORS[m] for m in METHODS])
            ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10)
            ax.set(title=key.replace("_", " ").title(), ylim=(0, max(.05, float(ordered[key].max()) * 1.22)))
            ax.grid(axis="y", alpha=.2)
        fig.suptitle("All 707 images: equal image weight, annotators averaged within each image\nBest pre-bilateral filter values; no bilateral", fontsize=16)
        fig.savefig(self.out / "graphs/overview.png", dpi=140)
        plt.show(); plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)
        for ax, key in zip(axes[0], ["pq", "pixel_dice"]):
            ax.scatter(self.paired[f"before_{key}"], self.paired[f"after_{key}"], s=13, alpha=.5, color=METHOD_COLORS["after"])
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set(xlabel="Before all conditions", ylabel="After all conditions", title=f"Paired image {key}", xlim=(0, 1), ylim=(0, 1))
        for ax, key in zip(axes[1], ["pq", "pixel_dice"]):
            ax.hist(self.paired[f"delta_{key}"], bins=40, color=METHOD_COLORS["after"], edgecolor="white")
            ax.axvline(0, color="black", linewidth=1)
            ax.set(xlabel=f"After minus before: {key}", ylabel="Physical images", title="Distribution across all 707 images")
        fig.savefig(self.out / "graphs/paired_changes.png", dpi=140)
        plt.show(); plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)
        for ax, frame, group, key in [(axes[0, 0], self.by_split, "split", "pq"),
            (axes[0, 1], self.by_split, "split", "pixel_dice"),
            (axes[1, 0], self.by_cohort, "annotator_count", "pq"),
            (axes[1, 1], self.by_cohort, "annotator_count", "pixel_dice")]:
            pivot = frame.pivot(index=group, columns="method", values=key)[list(METHODS)]
            pivot.plot.bar(ax=ax, color=[METHOD_COLORS[m] for m in METHODS], rot=0)
            ax.set(title=f"{key} by {group}", ylabel="Image-balanced mean")
            ax.legend(["Original", "Before conditions", "All conditions"], fontsize=9)
        fig.savefig(self.out / "graphs/split_and_annotators.png", dpi=140)
        plt.show(); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(18, 6), constrained_layout=True)
        reasons = ["undersized", "oversized", "excessive_span", "touching_edge_or_outside"]
        axes[0].barh(["Area below minimum", "Area above maximum", "Span too large", "Solar edge / outside"], self.audit[reasons].sum(), color=METHOD_COLORS["after"])
        axes[0].set(title="Component rejection reasons (reasons can overlap)", xlabel="Components across 707 images")
        lost = self.removed.groupby("source")[["true_filament_pixels_removed", "false_foreground_pixels_removed"]].mean().sum()
        bars = axes[1].bar(["True filament removed", "False foreground removed"], lost, color=["#e06c65", "#488def"])
        axes[1].bar_label(bars, fmt="%.0f", padding=3)
        axes[1].set(title="Cost and benefit of the combined conditions", ylabel="Pixels (annotator mean per image, summed)")
        fig.savefig(self.out / "graphs/rejection_tradeoff.png", dpi=140)
        plt.show(); plt.close(fig)

    def show_stages(self, source):
        record = self.record_map[source]
        branch = self.branch(record)
        original = cv2.imread(str(self.data / record["source"]), cv2.IMREAD_GRAYSCALE)
        base, name = self.cache / record["split"], record["output_name"]
        mask = branch["disk_mask"]
        with np.load(base / "float_stages" / Path(name).with_suffix(".npz"), allow_pickle=False) as z:
            radial, background = z["radial"], z["background"]
        def scaled(a):
            return to_uint8(robust_unit(a, mask, self.cfg["normalization_percentiles"])[0])
        limit = max(float(np.percentile(np.abs(branch["laplacian"][mask]), 99)), 1e-6)
        panels = [("1 Original", original), ("2 Solar disk", mask),
            ("3 Disk masked", np.where(mask, original, 0)),
            ("4 Median 3 x 3", cv2.medianBlur(original, 3) * mask),
            ("5 Radial correction", scaled(radial)), ("6 Polynomial background", scaled(background)),
            ("7 Corrected image", scaled(branch["corrected"])), ("8 Best CLAHE: 1.0, 4 x 4", branch["clahe"]),
            ("9 Best normalization: 5, 99.5", branch["enhanced"]),
            ("10 Signed Laplacian", to_uint8(.5 + .5 * branch["laplacian"] / limit) * mask),
            ("11 Before final conditions", branch["before"]), ("12 Safe solar interior", branch["safe"]),
            ("13 Removed whole components", branch["removed"]), ("14 After ALL conditions", branch["after"]),
            ("15 RGB: original, enhanced, after", np.stack([original, branch["enhanced"], branch["after"].astype(np.uint8) * 255], axis=-1))]
        fig, axes = plt.subplots(3, 5, figsize=(18, 11), constrained_layout=True)
        for ax, (title, array) in zip(axes.flat, panels):
            ax.imshow(array, cmap="gray", vmin=0, vmax=1 if array.dtype == bool else 255, interpolation="nearest")
            ax.set_title(title, fontsize=10); ax.axis("off")
        fig.suptitle(record["name"] + " | every condition applied after all image filters | no bilateral", fontsize=14)
        fig.savefig(self.out / "graphs" / (Path(record["name"]).stem + "_stages.png"), dpi=140)
        plt.show(); plt.close(fig)

    def show_ranked(self, table, title):
        display(Markdown(f"### {title}: ranked by after-condition PQ across each image's annotators"))
        selected = self.paired.set_index("source").loc[table.source].reset_index()
        display(selected[["image", "split", "annotator_count", "before_pq", "after_pq", "delta_pq",
                          "before_pixel_dice", "after_pixel_dice"]].round(4))
        for rank, source in enumerate(table.source, 1):
            record = self.record_map[source]
            stem = Path(record["output_name"]).stem
            folder = self.out / "assets" / stem
            # Match section 19's large two-panel pages (18 x 10.8 inches).
            fig, axes = plt.subplots(1, 2, figsize=(18, 10.8), constrained_layout=True)
            for ax, method in zip(axes, ("before", "after")):
                image = np.asarray(Image.open(folder / f"{method}_instances.png"))
                row = self.per_image[(self.per_image.source == source) & (self.per_image.method == method)].iloc[0]
                ax.imshow(image, interpolation="nearest")
                ax.set_title(f"{METHOD_LABELS[method]}\nPQ {row.pq:.4f} | Dice {row.pixel_dice:.4f} | {int(row.pred_instances)} components", fontsize=13)
                ax.axis("off")
            fig.suptitle(f"{title} #{rank}: {record['name']} | {len(record['image_ids'])} original annotator set(s)", fontsize=16)
            plt.show(); plt.close(fig)

    def conclusion(self):
        indexed = self.overall.set_index("method")
        before, after = indexed.loc["before"], indexed.loc["after"]
        b = self.cfg["annotation_area_filter"]
        improved = int((self.paired.delta_pq > 1e-12).sum())
        worsened = int((self.paired.delta_pq < -1e-12).sum())
        return (f"Evaluated **707 physical images**, **1,154 independent annotation views**, and **8,199 original instances**. "
            f"Bilateral is **disabled**. Best pre-bilateral settings: CLAHE {self.cfg['clahe_clip_limit']}, grid {self.cfg['clahe_grid']}; "
            f"post-CLAHE normalization {self.cfg['post_clahe_normalization_percentiles']}; original signed 3×3 Laplacian.\n\n"
            f"All conditions are applied together after thresholding and optional closing: area **{b['minimum_candidate_area_px']:,}–"
            f"{b['maximum_candidate_area_px']:,} px**, longest bounding-box side **≤ {b['maximum_candidate_bbox_span_px']} px**, "
            "and every component pixel strictly within R − max(8 px, 0.02 R). A whole component is rejected if any rule fails.\n\n"
            f"Image-balanced **PQ {before.pq:.4f} → {after.pq:.4f}**, **Dice {before.pixel_dice:.4f} → {after.pixel_dice:.4f}**, "
            f"**IoU {before.pixel_iou:.4f} → {after.pixel_iou:.4f}**. PQ improved on {improved} images, worsened on {worsened}, "
            f"and was unchanged on {707-improved-worsened}. Removed {int(self.audit.components_removed.sum()):,} components; "
            "no retained component touches the excluded perimeter or lies outside it.\n\n"
            "**Control finding:** the output is pixel-identical to the previous all-707 final mask on all 707 images. "
            "The earlier implementation already reapplies the same rules at the end; making the order explicit reproduces that result.\n\n"
            "The size bounds were fitted on the original training split, and the filter values came from six training previews. "
            "All-707 scores are descriptive in-sample/validation summaries, not an unseen-test estimate. See the separate train/validation tables. "
            "Ground truth is never clipped or filtered, so lost real limb filaments remain false negatives.")

    @staticmethod
    @lru_cache(maxsize=96)
    def image_uri(path, side=1024):
        path = Path(path)
        with Image.open(path) as source:
            image = source.copy()
        photo = path.suffix.lower() in (".jpeg", ".jpg")
        image.thumbnail((side, side), Image.Resampling.LANCZOS if photo else Image.Resampling.NEAREST)
        stream = BytesIO()
        if photo:
            image.convert("RGB").save(stream, format="JPEG", quality=90)
        else:
            image.save(stream, format="PNG", compress_level=6)
        return "data:image/" + ("jpeg" if photo else "png") + ";base64," + base64.b64encode(stream.getvalue()).decode("ascii")

    @staticmethod
    def gallery_css():
        return """<style>
        .postexp{font:16px/1.5 system-ui,sans-serif;color:var(--vscode-editor-foreground,var(--jp-ui-font-color1,#202a35));
          background:var(--vscode-editor-background,var(--jp-layout-color0,#fff));max-width:2200px}
        .postexp section{border-bottom:3px solid #7c929d;padding:20px 0 36px;scroll-margin-top:85px}
        .postexp .panels{width:100%;table-layout:fixed;border-spacing:12px;border-collapse:separate}
        .postexp .panels td{width:50%;vertical-align:top;padding:0;border:0;background:transparent}
        .postexp figure{margin:0}.postexp img{display:block;width:100%;max-width:1024px;height:auto;background:#16161c}
        .postexp figcaption{font-size:15px;padding:8px 0;overflow-wrap:anywhere}
        .postexp h2{font-size:27px}.postexp h3{font-size:23px}.postexp h4{font-size:19px}
        .postexp .scores{border-collapse:collapse;font-size:14px;width:100%}
        .postexp .scores th,.postexp .scores td{border:1px solid #8998a3;padding:8px;text-align:left}
        .postexp a{color:var(--vscode-textLink-foreground,var(--jp-content-link-color,#126f97))}
        .postexp .legend{border:1px solid #8998a3;padding:12px;margin:15px 0}
        .postexp .swatch{display:inline-block;width:15px;height:15px;vertical-align:middle;margin:0 4px 0 14px}
        .postexp details{padding:10px;border:1px solid #8998a3;margin:15px 0}
        @media(max-width:850px){.postexp{font-size:13px}.postexp .scores{font-size:10px}}
        </style>"""

    @staticmethod
    def panel_rows(panels):
        rows = []
        for start in range(0, len(panels), 2):
            pair = panels[start:start + 2]
            if len(pair) == 1:
                pair.append("")
            rows.append("<tr>" + "".join('<td width="50%" style="width:50%;vertical-align:top">' + p + '</td>' for p in pair) + "</tr>")
        return '<table class="panels" role="presentation" width="100%" style="table-layout:fixed;width:100%"><tbody>' + "".join(rows) + "</tbody></table>"

    def gallery_section(self, source, document_dir=None, section_id=None):
        document_dir = Path(document_dir or self.out)
        record = self.record_map[source]
        stem = Path(record["output_name"]).stem
        e = html.escape
        folder = self.out / "assets" / stem
        prior = self.previous / "assets" / stem
        selected = self.metrics[self.metrics.source == source]
        means = self.per_image[self.per_image.source == source].set_index("method")
        def figure(path, caption, native=None):
            uri = self.image_uri(str(path))
            url = quote(os.path.relpath(native or path, document_dir).replace(os.sep, "/"), safe="/:")
            return (f'<figure><a href="{e(url, quote=True)}" target="_blank" rel="noopener">'
                    f'<img src="{uri}" loading="lazy" decoding="async" width="1024" height="1024" '
                    f'style="width:100%;max-width:1024px;height:auto" alt="{e(caption, quote=True)}"></a>'
                    f'<figcaption>{e(caption)} · click for native 2048 × 2048</figcaption></figure>')
        rank = self.paired.set_index("source").loc[source]
        result = [f'<section id="{e(section_id or stem, quote=True)}" data-image="{e(record["name"], quote=True)}">',
            f'<h3>{e(record["name"])}</h3><p>{e(record["split"])} | {len(record["image_ids"])} original annotation set(s) | '
            f'PQ {rank.before_pq:.4f} → {rank.after_pq:.4f} (Δ {rank.delta_pq:+.4f}) | '
            f'Dice {rank.before_pixel_dice:.4f} → {rank.after_pixel_dice:.4f}</p>',
            self.panel_rows([figure(prior / "original.jpeg", "Original solar image"),
                             figure(prior / "original_instances.png", "Original preprocessing: connected candidates")]),
            '<h4>All final conditions applied together — no bilateral</h4>',
            self.panel_rows([figure(folder / f"{method}_instances.png",
                f'{METHOD_LABELS[method]} | PQ {means.loc[method,"pq"]:.4f}, Dice {means.loc[method,"pixel_dice"]:.4f}',
                self.out / f"native_{method}" / record["output_name"]) for method in ("before", "after")]),
            '<details><summary>Rejected whole components and condition audit</summary>',
            self.panel_rows([figure(folder / "removed.png", "Red: pixels removed with rejected components")]),
            self.audit[self.audit.source == source].drop(columns=["source"]).T.to_html(header=False, classes="scores"), '</details>',
            '<div class="legend">Pixel comparison: '
            '<span class="swatch" style="background:#32dc50"></span>TP: correct filament '
            '<span class="swatch" style="background:#468cff"></span>FP: extra foreground '
            '<span class="swatch" style="background:#16161c"></span>TN: correct background '
            '<span class="swatch" style="background:#ff5050"></span>FN: missed filament</div>']
        for view in record["image_ids"]:
            rows = selected[selected.image_id == view].set_index("method")
            result += [f'<h4>Original annotator {e(str(view))}</h4>', self.panel_rows([
                figure(folder / f"{view}_mask.png", f'Original unfiltered annotation union | {int(rows.loc["after","gt_instances"])} original GT instances'),
                figure(prior / f"{view}_overlay.jpg", "Original image with this annotator's filaments")])]
            comparisons = []
            for method in ("before", "after"):
                row = rows.loc[method]
                counts = " | ".join(f'{k}: {int(row["pixel_"+k.lower()]):,}' for k in ("TP", "FP", "TN", "FN"))
                comparisons.append(figure(folder / f"{view}_{method}_error.png",
                    f'{METHOD_LABELS[method]} | PQ {row.pq:.4f}, Dice {row.pixel_dice:.4f} | {counts}'))
            result += [self.panel_rows(comparisons)]
        table = selected[["image_id", "method", "gt_instances", "pred_instances", "pq", "sq", "rq",
                          "pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall"]].copy()
        table["method"] = table.method.map(METHOD_LABELS)
        result += [table.round(4).to_html(index=False, classes="scores"), '</section>']
        return "".join(result)

    def html_document(self, title, body):
        return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'><title>" + html.escape(title) +
            "</title><style>body{margin:24px auto;padding:0 24px;max-width:2200px;background:#fff;color:#202a35;font-family:system-ui}"
            "nav{position:sticky;top:0;background:#fff;padding:12px;border-bottom:1px solid #8b9da6;z-index:10}"
            "nav a{margin-right:14px}nav input{font:inherit;padding:6px;width:230px}"
            "table{border-collapse:collapse}td,th{padding:7px;border:1px solid #bcc5cb}</style></head><body>" +
            self.gallery_css() + '<div class="postexp">' + body + "</div>"
            "<script>document.querySelectorAll('input[data-search]').forEach(i=>i.addEventListener('input',()=>{"
            "const q=i.value.toLowerCase();document.querySelectorAll('section[data-image]').forEach(s=>s.hidden=!s.dataset.image.toLowerCase().includes(q));}));</script>"
            "</body></html>")

    def export_html(self):
        sections = []
        page_links = []
        for start in range(0, 707, 25):
            page = start // 25 + 1
            page_name = f"page_{page:02d}.html"
            page_links.append(f'<a href="gallery/{page_name}">{start+1}–{min(start+25,707)}</a>')
            nav = '<nav><a href="../report.html">Metrics and rankings</a><a href="../all_707.html">All 707</a>'
            if page > 1:
                nav += f'<a href="page_{page-1:02d}.html">Previous 25</a>'
            if start + 25 < 707:
                nav += f'<a href="page_{page+1:02d}.html">Next 25</a>'
            nav += '<input data-search placeholder="Find image filename"></nav>'
            chunk = []
            for record in self.records[start:start + 25]:
                # All-page links are relative to the output root; page links one level deeper.
                section = self.gallery_section(record["source"], self.out)
                sections.append(section)
                # Only hrefs change. Embedded data:image previews are shared verbatim.
                import re
                section_page = re.sub(r'href="([^"#][^"]*)"', lambda m: 'href="../' + m.group(1) + '"', section)
                chunk.append(section_page)
            title = f"Images {start+1}–{min(start+25,707)} of 707"
            (self.out / "gallery" / page_name).write_text(self.html_document(title, nav + f'<h1>{title}</h1>' + "".join(chunk)), encoding="utf-8")
            print(f"HTML: {min(start+25,707)}/707 image comparisons", flush=True)
        nav = '<nav><a href="report.html">Metrics and best/worst 10</a><input data-search placeholder="Find image filename"></nav>'
        intro = ("<h1>All 707: final size and solar-boundary conditions</h1><p>Best filter values before bilateral; bilateral disabled. "
                 "2048 × 2048 masks for every metric. Embedded 1024-pixel previews in two large columns; click for native images. "
                 "Every original annotator is scored separately; annotations are never trimmed to the solar disk.</p>")
        (self.out / "all_707.html").write_text(self.html_document("All 707 combined-condition comparisons", nav + intro + "".join(sections)), encoding="utf-8")
        section_map = {r["source"]: section for r, section in zip(self.records, sections)}
        report = ['<nav><a href="all_707.html">All 707 images</a><a href="#best10">Top 10</a><a href="#worst10">Worst 10</a></nav>',
                  '<h1>Solar filament experiment: all final conditions together</h1>']
        for paragraph in self.conclusion().split("\n\n"):
            report.append('<p>' + html.escape(paragraph).replace("**", "") + '</p>')
        for title, table in [("Image-balanced metrics over 707 images", self.overall),
                              ("Train / validation", self.by_split), ("Annotation cohorts", self.by_cohort),
                              ("Secondary pooled annotation-view counts", self.pooled)]:
            report += [f'<h2>{title}</h2>', table.round(4).to_html(index=False, classes="scores")]
        for name in ("overview", "paired_changes", "split_and_annotators", "rejection_tradeoff"):
            report.append(f'<img style="width:100%;max-width:2200px" src="{self.image_uri(str(self.out / "graphs" / (name+".png")), 2200)}" alt="{name}">')
        report += ['<h2>Complete gallery</h2><p><a href="all_707.html">All 707 on one page</a></p><p>' + ' · '.join(page_links) + '</p>']
        for title, table, anchor in [("Top 10", self.best10, "best10"), ("Worst 10", self.worst10, "worst10")]:
            report += [f'<h2 id="{anchor}">{title} by final image-mean PQ</h2>']
            report += [section_map[source].replace('<section id="', '<section id="'+anchor+'-') for source in table.source]
        report += ['<h2>Download metric tables</h2><p>' + ' · '.join(f'<a href="{name}.csv">{name}</a>' for name in self.tables) + '</p>']
        (self.out / "report.html").write_text(self.html_document("707-image combined-condition report", "".join(report)), encoding="utf-8")
        seg_write_json(self.out / "completion.json", {"images": 707, "annotation_views": 1154, "original_gt_instances": 8199,
            "methods": list(METHODS), "metric_rows": len(self.metrics), "gallery_pages": len(page_links),
            "top_images": len(self.best10), "worst_images": len(self.worst10), "bilateral_enabled": False,
            "native_shape": [2048, 2048], "display_side_px": 1024, "embedded_previews": True,
            "all_conditions_simultaneous": True, "prior_final_identical_images": int(self.audit.prior_final_identical.sum()),
            "remaining_unsafe_pixels": int(self.audit.remaining_unsafe_pixels.sum()), "run_signature": self.signature,
            "errors": len(seg_read_json(self.out / "errors.json"))})
        return self.out / "report.html", self.out / "all_707.html"

