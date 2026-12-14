"""Post-training calibration stage, separately fingerprinted from trained weights."""


def calibrate_shared_mask_threshold(study):
    grid = (.15, .25, .35, .40, .45, .47, .50, .55)
    checkpoint_hash = seg_sha256(study.out / "models/E1_mask/last.pt")
    provenance = {"training_signature": study.signature, "checkpoint_sha256": checkpoint_hash,
                  "calibration_source_sha256": CALIBRATION_SOURCE_SHA256,
                  "calibration_images": [r["name"] for r in study.calibration],
                  "grid": list(grid), "min_area": study.settings["min_area"]}
    path = study.out / "postprocessing/shared_mask_threshold.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["provenance"] != provenance:
            raise ValueError("Mask threshold calibration provenance changed")
        return float(result["threshold"]), pd.read_csv(study.out / "tables/shared_mask_threshold_sweep.csv")
    def measure(record):
        p = load_structure_prediction(study, "E1_mask", record)["mask"][0]
        truths = [study.base.ground_truth(record, view) for view in record["image_ids"]]
        rows = []
        for threshold in grid:
            labels = cv2.connectedComponents((p >= threshold).astype(np.uint8), connectivity=8)[1]
            labels = compact_labels(labels, study.settings["min_area"])
            scores = [seg_evaluate(labels, truth)[0] for truth in truths]
            rows.append({"image": record["name"], "date": record["group"], "threshold": threshold,
                         "pq": np.mean([s["pq"] for s in scores]),
                         "pixel_dice": np.mean([s["pixel_dice"] for s in scores])})
        return rows
    rows = []
    with ThreadPoolExecutor(max_workers=study.settings["workers"]) as pool:
        futures = [pool.submit(measure, record) for record in study.calibration]
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if i % 25 == 0 or i == len(futures):
                structure_log(f"Shared threshold calibrated on {i}/{len(futures)} calibration images")
    per_image = pd.DataFrame(rows)
    sweep = per_image.groupby("threshold", as_index=False)[["pq", "pixel_dice"]].mean()
    best = sweep.sort_values(["pq", "pixel_dice", "threshold"], ascending=False).iloc[0]
    if best.pq <= .02 and study.settings["mode"] != "smoke":
        raise RuntimeError("Baseline remains inadequate after calibration; increase the matched training budget before structural comparisons")
    per_image.to_csv(study.out / "tables/shared_mask_threshold_per_image.csv", index=False)
    sweep.to_csv(study.out / "tables/shared_mask_threshold_sweep.csv", index=False)
    atomic_json(path, {"provenance": provenance, "threshold": float(best.threshold),
                "calibration_pq": float(best.pq), "calibration_dice": float(best.pixel_dice),
                "evaluation_labels_used": False, "policy": "Choose on E1 calibration images; freeze for every E1-E6 model comparison"})
    return float(best.threshold), sweep


def apply_shared_mask_threshold(study):
    threshold, sweep = calibrate_shared_mask_threshold(study)
    for suffix in ("per_image.csv", "per_annotator.csv"):
        original = study.out / "tables" / ("E1_mask_"+suffix)
        diagnostic = study.out / "tables" / ("diagnostic_E1_initial_threshold_"+suffix)
        if original.exists() and not diagnostic.exists():
            import shutil
            shutil.copy2(original, diagnostic)
    study.settings["threshold"] = threshold
    structure_log(f"Frozen shared foreground threshold from calibration images: {threshold:.2f}")
    metrics = evaluate_structure_arm(study, "E1_mask")
    structure_head_preview(study, "E1_mask")
    return threshold, sweep, metrics
