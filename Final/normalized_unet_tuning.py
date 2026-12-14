"""Warm-start hyperparameter search embedded in the tuning notebook.

Uses the baseline's frozen preparation, architecture, split and exact matching
functions. No baseline files are written. Validation is a selection set.
"""
import html
from types import SimpleNamespace


DEFAULT_TRIALS = [
    {"name": "low_lr", "learning_rate": 1e-4, "weight_decay": 1e-4,
     "positive_weight": 20., "dice_weight": .5, "accumulation": 4},
    {"name": "medium_lr", "learning_rate": 3e-4, "weight_decay": 1e-4,
     "positive_weight": 20., "dice_weight": .5, "accumulation": 4},
    {"name": "precision_loss", "learning_rate": 1e-4, "weight_decay": 1e-4,
     "positive_weight": 5., "dice_weight": .7, "accumulation": 4},
    {"name": "regularized", "learning_rate": 1e-4, "weight_decay": 1e-3,
     "positive_weight": 10., "dice_weight": .7, "accumulation": 8},
]


def tuning_loss(logits, target, positive_weight, dice_weight):
    """Compute both terms in float32, including under mixed precision."""
    if not 0 <= dice_weight <= 1 or positive_weight <= 0:
        raise ValueError("Invalid loss weights")
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=logits.new_tensor(positive_weight))
    probability = logits.sigmoid()
    intersection = (probability * target).sum((1, 2, 3))
    dice = (2 * intersection + 1) / (
        probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return (1 - dice_weight) * bce + dice_weight * (1 - dice).mean()


def sparse_ground_truth(masks, shape):
    """Retain each original instance independently, including overlapping GT."""
    indices = []
    for mask in masks:
        mask = np.asarray(mask, bool)
        if mask.shape != tuple(shape) or not mask.any():
            raise ValueError("GT must be nonempty on the native grid")
        indices.append(np.flatnonzero(mask).astype(np.int32))
    union = (np.unique(np.concatenate(indices)) if indices else np.empty(0, np.int32))
    return {"instances": indices, "union": union, "shape": tuple(shape)}


def score_sparse_labels(labels, truth, min_area=0, areas=None):
    """Exact reference IoU matching with sparse, unmodified GT coordinates.

    Removing entire small components never clips or changes GT. Columns for
    removed predictions are excluded before one-to-one matching.
    """
    if labels.shape != truth["shape"] or min_area < 0:
        raise ValueError("Invalid label geometry or minimum area")
    flat = labels.ravel()
    if areas is None:
        areas = np.bincount(flat)
    kept = np.flatnonzero((areas >= min_area) & (np.arange(len(areas)) > 0))
    iou = np.zeros((len(truth["instances"]), len(kept)), float)
    for g, indices in enumerate(truth["instances"]):
        intersections = np.bincount(flat[indices], minlength=len(areas))[kept]
        iou[g] = intersections / (len(indices) + areas[kept] - intersections)
    matches = seg_match_instances(iou)
    tp = len(matches)
    keep_lookup = np.zeros(len(areas), bool)
    keep_lookup[kept] = True
    pixel_tp = int(keep_lookup[flat[truth["union"]]].sum())
    pred_area = int(areas[kept].sum())
    pixel_fp, pixel_fn = pred_area - pixel_tp, len(truth["union"]) - pixel_tp
    return {**seg_instance_scores(tp, len(kept) - tp, len(iou) - tp,
                                  sum(v for _, _, v in matches)),
            **seg_pixel_scores(pixel_tp, pixel_fp, pixel_fn,
                               labels.size - pixel_tp - pixel_fp - pixel_fn),
            "instance_tp": tp, "instance_fp": len(kept) - tp,
            "instance_fn": len(iou) - tp, "pred_instances": len(kept)}


def summarize_tuning_rows(rows):
    """Equal annotator weights within each image, then equal image weights."""
    frame = pd.DataFrame(rows)
    per_image = frame.groupby(["threshold", "min_area", "image"], as_index=False)[SCORE_COLUMNS].mean()
    summary = per_image.groupby(["threshold", "min_area"], as_index=False)[SCORE_COLUMNS].mean()
    summary["images"] = per_image.groupby(["threshold", "min_area"]).size().to_numpy()
    return frame, per_image, summary


def rank_tuning(frame, objective="pq", dice_floor=None):
    if objective not in ("pq", "pixel_dice"):
        raise ValueError("Objective must be pq or pixel_dice")
    eligible = frame if dice_floor is None else frame[frame.pixel_dice >= dice_floor]
    if eligible.empty:
        raise ValueError("No candidate satisfies the Dice floor")
    secondary = "pixel_dice" if objective == "pq" else "pq"
    return eligible.sort_values([objective, secondary], ascending=False, kind="stable")


def prepare_tuning(data_root, baseline_root, output_root, trials=None, seed=42,
                   objective="pq", pilot_epochs=1, finalist_epochs=3, finalists=2,
                   workers=4, smoke=False):
    """Check provenance, reuse prepared inputs read-only, and freeze search plan."""
    baseline_root, output_root = Path(baseline_root).resolve(), Path(output_root).resolve()
    if output_root == baseline_root or output_root.is_relative_to(baseline_root):
        raise ValueError("Tuning outputs must be outside the baseline directory")
    if objective not in ("pq", "pixel_dice"):
        raise ValueError("Objective must be pq or pixel_dice")
    trials = copy.deepcopy(DEFAULT_TRIALS if trials is None else trials)
    if not trials or not 1 <= pilot_epochs <= finalist_epochs or not 1 <= finalists <= len(trials):
        raise ValueError("Invalid search budget")
    names = [t["name"] for t in trials]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names):
        raise ValueError("Trial names must be unique plain directory names")
    for t in trials:
        if (t["learning_rate"] <= 0 or t["weight_decay"] < 0 or t["positive_weight"] <= 0
                or not 0 <= t["dice_weight"] <= 1 or t["accumulation"] < 1
                or int(t["accumulation"]) != t["accumulation"]):
            raise ValueError("Invalid trial configuration")
    checkpoint_path = baseline_root / "checkpoints/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_hash = seg_sha256(checkpoint_path)
    completion = json.loads((baseline_root / "training_complete.json").read_text())
    if checkpoint_hash != completion["checkpoint_sha256"] or completion.get("smoke"):
        raise ValueError("Baseline must be the completed full-run checkpoint")
    # Construct the experiment in the NEW output directory only.
    experiment = AnnotatedTrainExperiment(data_root, output_root / "data", smoke=False)
    if checkpoint["experiment_signature"] != experiment.signature:
        raise ValueError("Baseline dataset/preprocessing implementation differs")
    prepared = json.loads((baseline_root / "preparation_complete.json").read_text())
    if prepared["signature"] != experiment.signature:
        raise ValueError("Prepared baseline signature mismatch")
    original_paths = experiment.paths

    def readonly_paths(record):
        result = original_paths(record)
        return {k: ({v: baseline_root / p.relative_to(experiment.out) for v, p in value.items()}
                    if isinstance(value, dict) else baseline_root / value.relative_to(experiment.out))
                for k, value in result.items()}

    experiment.paths = readonly_paths
    if smoke:
        experiment.train_records = experiment.train_records[:2]
        experiment.val_records = experiment.val_records[:2]
    # Verify every input consumed by this run before training. No preparation writes.
    for record in experiment.train_records + experiment.val_records:
        paths = experiment.paths(record)
        metadata = json.loads(paths["metadata"].read_text())
        if metadata["signature"] != experiment.signature:
            raise ValueError("Prepared image has incompatible provenance")
        for p in [paths["image"], *paths["targets"].values()]:
            if seg_sha256(p) != metadata["output_sha256"].get(p.name + ":" + p.parent.name):
                raise ValueError(f"Prepared input hash mismatch: {p}")
    plan = {"version": "warmstart-pq-search-v1", "baseline_sha256": checkpoint_hash,
            "experiment_signature": experiment.signature, "trials": trials, "seed": seed,
            "objective": objective, "pilot_epochs": pilot_epochs, "finalist_epochs": finalist_epochs,
            "finalists": finalists, "smoke": smoke,
            "train_images": len(experiment.train_records), "val_images": len(experiment.val_records),
            "tuning_implementation_sha256": TUNING_IMPLEMENTATION_SHA256,
            "validation_scope": "Same selection set as baseline; no independent test claim"}
    plan_path = output_root / "search_plan.json"
    if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Search plan changed; use a new OUTPUT_ROOT")
    atomic_json(plan_path, plan)
    truth = {r["name"]: {view: sparse_ground_truth(experiment.ground_truth(r, view), r["coco_shape"])
                         for view in r["image_ids"]} for r in experiment.val_records}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not smoke:
        raise RuntimeError("Full tuning requires a CUDA-enabled PyTorch kernel")
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return SimpleNamespace(experiment=experiment, baseline=baseline_root, out=output_root,
        checkpoint=checkpoint, checkpoint_hash=checkpoint_hash, plan=plan,
        signature=payload_hash(plan), truth=truth, device=device, workers=max(1, int(workers)),
        amp=device.type == "cuda", seed=seed, objective=objective, smoke=smoke)


def tuning_log(ctx, text):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + text
    print(line, flush=True)
    with (ctx.out / "tuning.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def tuning_model(ctx, state=None):
    model = ThreeLevelUNet(ctx.checkpoint["base_channels"]).to(ctx.device)
    model.load_state_dict(ctx.checkpoint["model"] if state is None else state)
    return model


def score_probability_grid(ctx, record, probability, thresholds, min_areas):
    rows = []
    for threshold in thresholds:
        _, labels = cv2.connectedComponents((probability >= threshold).astype(np.uint8), connectivity=8)
        areas = np.bincount(labels.ravel())
        for min_area in min_areas:
            for view, truth in ctx.truth[record["name"]].items():
                rows.append({"image": record["name"], "annotator": view,
                    "threshold": float(threshold), "min_area": int(min_area),
                    **score_sparse_labels(labels, truth, min_area, areas)})
    return rows


@torch.inference_mode()
def evaluate_tuning(ctx, model, prefix, thresholds=(.5,), min_areas=(0,)):
    """Infer once per image and bound concurrent native-grid scoring jobs."""
    model.eval()
    pending, rows = [], []
    with ThreadPoolExecutor(max_workers=ctx.workers) as pool:
        for index, record in enumerate(ctx.experiment.val_records, 1):
            image = cv2.imread(str(ctx.experiment.paths(record)["image"]), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != tuple(record["coco_shape"]):
                raise ValueError("Invalid native prepared input")
            x = torch.from_numpy(image[None, None].copy()).to(ctx.device, dtype=torch.float32).div_(255)
            with torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=ctx.amp):
                probability = model(x).sigmoid().float()[0, 0].cpu().numpy()
            if not np.isfinite(probability).all():
                raise FloatingPointError("Nonfinite validation probability")
            pending.append(pool.submit(score_probability_grid, ctx, record, probability, thresholds, min_areas))
            if len(pending) >= ctx.workers * 2:
                rows.extend(pending.pop(0).result())
            if index % 50 == 0:
                tuning_log(ctx, f"{prefix}: evaluated {index}/{len(ctx.experiment.val_records)} images")
        for future in pending:
            rows.extend(future.result())
    frame, images, summary = summarize_tuning_rows(rows)
    folder = ctx.out / "evaluation"
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder / f"{prefix}_per_annotator.csv", index=False)
    images.to_csv(folder / f"{prefix}_per_image.csv", index=False)
    summary.to_csv(folder / f"{prefix}_summary.csv", index=False)
    return summary


def train_tuning_trial(ctx, trial, total_epochs):
    """Resume each trial's own optimizer; never resume the baseline optimizer."""
    folder = ctx.out / "trials" / trial["name"]
    folder.mkdir(parents=True, exist_ok=True)
    signature = payload_hash({"search": ctx.signature, "trial": trial})
    model = tuning_model(ctx)
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial["learning_rate"],
                                 weight_decay=trial["weight_decay"])
    # Reduce before early stopping can exhaust the finalist budget.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=0, threshold=1e-6, threshold_mode="abs", min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.amp)
    last, best_path = folder / "last.pt", folder / "best.pt"
    history, best_value, start = [], -float("inf"), 0
    if last.is_file():
        state = torch.load(last, map_location=ctx.device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Trial checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_value, start = state["history"], state["best_value"], state["epoch"]
    dataset = AnnotatorDataset(ctx.experiment, ctx.experiment.train_records, augment=True, seed=ctx.seed)
    for epoch in range(start, total_epochs):
        started = time.perf_counter()
        # Same image order, augmentations and annotator schedule across trials.
        schedule_epoch = ctx.checkpoint["epoch"] + epoch
        seed_everything(ctx.seed + schedule_epoch)
        dataset.epoch = schedule_epoch
        generator = torch.Generator().manual_seed(ctx.seed + schedule_epoch)
        loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0,
                            pin_memory=ctx.amp, generator=generator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        lr_used = float(optimizer.param_groups[0]["lr"])
        for step, (x, y) in enumerate(loader, 1):
            x, y = x.to(ctx.device, non_blocking=ctx.amp), y.to(ctx.device, non_blocking=ctx.amp)
            accumulation = trial["accumulation"]
            group_start = ((step - 1) // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            with torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=ctx.amp):
                loss = tuning_loss(model(x), y, trial["positive_weight"], trial["dice_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {trial['name']} epoch {epoch+1}")
            scaler.scale(loss / group_size).backward()
            total_loss += float(loss.detach())
            if step % accumulation == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if step % 100 == 0 or step == len(loader):
                tuning_log(ctx, f"{trial['name']} epoch {epoch+1}/{total_epochs} step {step}/{len(loader)} loss={total_loss/step:.5f}")
        prefix = f"{trial['name']}_epoch_{epoch+1:02d}"
        score = evaluate_tuning(ctx, model, prefix).iloc[0].to_dict()
        value = float(score[ctx.objective])
        improved = value > best_value + 1e-6
        best_value = max(best_value, value)
        scheduler.step(value)
        row = {"epoch": epoch + 1, "train_loss": total_loss / len(loader),
               "learning_rate": lr_used, "next_learning_rate": float(optimizer.param_groups[0]["lr"]),
               "seconds": time.perf_counter() - started, **score}
        history.append(row)
        state = {"signature": signature, "epoch": epoch+1, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "history": history, "best_value": best_value,
                 "trial": trial, "baseline_sha256": ctx.checkpoint_hash,
                 "base_channels": ctx.checkpoint["base_channels"]}
        atomic_checkpoint(last, state)
        if improved:
            atomic_checkpoint(best_path, state)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        tuning_log(ctx, f"{trial['name']} epoch {epoch+1}: PQ={score['pq']:.6f} Dice={score['pixel_dice']:.6f} seconds={row['seconds']:.1f}")
    if not best_path.is_file():
        raise RuntimeError("Trial did not produce a best checkpoint")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    best_row = best["history"][-1]
    del model, optimizer, scheduler, scaler
    if ctx.amp:
        torch.cuda.empty_cache()
    return {"name": trial["name"], "epoch": best["epoch"], **best_row,
            "checkpoint": str(best_path.relative_to(ctx.out)), **trial}


def run_tuning_search(ctx):
    baseline_file = ctx.out / "evaluation/baseline_raw_summary.csv"
    if baseline_file.is_file():
        baseline = pd.read_csv(baseline_file).iloc[0].to_dict()
    else:
        model = tuning_model(ctx)
        baseline = evaluate_tuning(ctx, model, "baseline_raw").iloc[0].to_dict()
        del model
    tuning_log(ctx, f"Baseline reproduced: PQ={baseline['pq']:.6f} Dice={baseline['pixel_dice']:.6f}")
    raw = {"baseline": {"name": "baseline", "epoch": ctx.checkpoint["epoch"],
                         "checkpoint": "baseline", **baseline}}
    pilot_rows = []
    for trial in ctx.plan["trials"]:
        row = train_tuning_trial(ctx, trial, ctx.plan["pilot_epochs"])
        raw[trial["name"]] = row
        pilot_rows.append(row)
        pd.DataFrame(raw.values()).to_csv(ctx.out / "raw_leaderboard.csv", index=False)
    promotion_path = ctx.out / "promotion.json"
    if promotion_path.is_file():
        promoted_names = json.loads(promotion_path.read_text())["names"]
    else:
        promoted_names = rank_tuning(pd.DataFrame(pilot_rows), ctx.objective).head(ctx.plan["finalists"])["name"].tolist()
        atomic_json(promotion_path, {"names": promoted_names, "criterion": ctx.objective})
    for name in promoted_names:
        trial = next(t for t in ctx.plan["trials"] if t["name"] == name)
        raw[name] = train_tuning_trial(ctx, trial, ctx.plan["finalist_epochs"])
        pd.DataFrame(raw.values()).to_csv(ctx.out / "raw_leaderboard.csv", index=False)
    ranked = rank_tuning(pd.DataFrame(raw.values()), ctx.objective)
    ranked.to_csv(ctx.out / "raw_leaderboard.csv", index=False)
    selected = ranked.iloc[0]
    path = (ctx.baseline / "checkpoints/best.pt" if selected["name"] == "baseline"
            else ctx.out / selected["checkpoint"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    export = {"model": state["model"], "base_channels": ctx.checkpoint["base_channels"],
              "baseline_sha256": ctx.checkpoint_hash, "search_signature": ctx.signature,
              "source_name": str(selected["name"]), "source_epoch": int(selected["epoch"])}
    atomic_checkpoint(ctx.out / "selected_raw.pt", export)
    atomic_json(ctx.out / "raw_selection.json", {"name": str(selected["name"]),
        "epoch": int(selected["epoch"]), "pq": float(selected.pq), "pixel_dice": float(selected.pixel_dice),
        "checkpoint_sha256": seg_sha256(ctx.out / "selected_raw.pt")})
    return ranked


def calibrate_tuning(ctx, thresholds=(.35, .4, .45, .5, .55, .6, .65, .7),
                     min_areas=(0, 64, 128, 209, 350)):
    """Identical postprocessing search for baseline and chosen fine-tuned model."""
    thresholds, min_areas = tuple(map(float, thresholds)), tuple(map(int, min_areas))
    if (not thresholds or not min_areas or any(not 0 < t < 1 for t in thresholds)
            or any(a < 0 for a in min_areas)):
        raise ValueError("Invalid calibration grid")
    atomic_json(ctx.out / "calibration_plan.json", {"thresholds": thresholds, "min_areas": min_areas,
        "matching": "original overlapping GT, one-to-one IoU strictly greater than 0.5",
        "scope": "selection on existing validation set"})
    selected = torch.load(ctx.out / "selected_raw.pt", map_location="cpu", weights_only=True)
    grids = []
    for name, state in (("baseline", ctx.checkpoint["model"]), ("selected", selected["model"])):
        model = tuning_model(ctx, state)
        grid = evaluate_tuning(ctx, model, f"{name}_calibration", thresholds, min_areas)
        grid["model"] = name
        grids.append(grid)
        del model
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(ctx.out / "calibration_grid.csv", index=False)
    # Compare equally calibrated alternatives; baseline is always eligible.
    best = rank_tuning(grid, ctx.objective).iloc[0]
    source = ctx.checkpoint["model"] if best.model == "baseline" else selected["model"]
    chosen_name = "baseline" if best.model == "baseline" else selected["source_name"]
    deployment = {"model": source, "base_channels": ctx.checkpoint["base_channels"],
                  "threshold": float(best.threshold), "min_area": int(best.min_area),
                  "source_name": chosen_name, "baseline_sha256": ctx.checkpoint_hash,
                  "search_signature": ctx.signature}
    atomic_checkpoint(ctx.out / "best_tuned.pt", deployment)
    report = {"smoke": ctx.smoke, "images": len(ctx.experiment.val_records),
        "selection_metric": ctx.objective, "selected_training_trial": chosen_name,
        "threshold": float(best.threshold), "min_area": int(best.min_area),
        "pq": float(best.pq), "pixel_dice": float(best.pixel_dice),
        "checkpoint_sha256": seg_sha256(ctx.out / "best_tuned.pt"),
        "baseline_sha256_unchanged": seg_sha256(ctx.baseline / "checkpoints/best.pt") == ctx.checkpoint_hash,
        "scope": "Validation selected model and postprocessing; independent performance not measured"}
    atomic_json(ctx.out / "result.json", report)
    return grid, report


@torch.inference_mode()
def predict_tuned(model, image, threshold, min_area, device, amp=True):
    """Inference uses the prepared image alone; reject whole small components."""
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(image[None, None])).to(device, dtype=torch.float32).div_(255)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        probability = model(x).sigmoid().float()[0, 0].cpu().numpy()
    _, labels = cv2.connectedComponents((probability >= threshold).astype(np.uint8), connectivity=8)
    areas = np.bincount(labels.ravel())
    keep = (areas >= min_area) & (np.arange(len(areas)) > 0)
    return probability, keep[labels]


def write_tuning_report(ctx, leaderboard, grid, result):
    baseline = pd.read_csv(ctx.out / "evaluation/baseline_raw_summary.csv").iloc[0]
    raw = rank_tuning(leaderboard, ctx.objective).iloc[0]
    baseline_calibrated = rank_tuning(grid[grid.model == "baseline"], ctx.objective).iloc[0]
    selected_calibrated = rank_tuning(grid[grid.model == "selected"], ctx.objective).iloc[0]
    comparison = pd.DataFrame([
        {"method": "Original weights, threshold 0.5, no cleanup", **baseline.to_dict()},
        {"method": f"Raw selected weights ({raw['name']})", "pq": raw.pq, "pixel_dice": raw.pixel_dice,
         "threshold": .5, "min_area": 0},
        {"method": "Original weights, calibrated", **baseline_calibrated.to_dict()},
        {"method": "Selected weights, calibrated", **selected_calibrated.to_dict()},
    ])[["method", "pq", "pixel_dice", "threshold", "min_area"]]
    comparison.to_csv(ctx.out / "comparison.csv", index=False)
    details = ("SMOKE CHECK ONLY" if ctx.smoke else
        f"{len(ctx.experiment.train_records)} training images; {len(ctx.experiment.val_records)} validation images")
    report_html = f'''<!doctype html><html><head><meta charset="utf-8"><title>U-Net tuning results</title>
    <style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#182530}}
    table{{border-collapse:collapse;font-size:14px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:right}}
    th:first-child,td:first-child{{text-align:left}}code{{background:#eee;padding:2px 5px}}</style></head><body>
    <h1>Normalized three-level U-Net: hyperparameter tuning</h1><p>{html.escape(details)}</p>
    <p>The original epoch-9 checkpoint, preprocessing, date-group split and original annotation masks are preserved.
    Every training trial starts from the same checkpoint with a fresh AdamW optimizer. Pilot trials use
    {ctx.plan['pilot_epochs']} full training epoch(s); {ctx.plan['finalists']} finalists run for a total of
    {ctx.plan['finalist_epochs']} fine-tuning epochs. Rank checkpoints by image-balanced {ctx.objective} at threshold 0.5.
    Then compare the original and selected weights on the identical threshold/minimum-area grid.</p>
    <h2>Comparison</h2>{comparison.to_html(index=False, float_format=lambda x: f'{x:.6f}')}
    <h2>Training search</h2>{leaderboard.to_html(index=False, float_format=lambda x: f'{x:.6g}')}
    <h2>Selected inference settings</h2><pre>{html.escape(json.dumps(result, indent=2))}</pre>
    <p><strong>Selection bias:</strong> this is the same validation set already used to select the baseline.
    It also selects the trials, epochs, threshold and cleanup here. Gains are validation improvements;
    independent generalization and leaderboard gains remain unmeasured. The finite staged search does not
    establish globally optimal hyperparameters. All original GT instances, including tiny ones, remain intact.</p>
    <p>Loss weighting controls the precision/recall tradeoff; see
    <a href="https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.BCEWithLogitsLoss.html">PyTorch BCEWithLogitsLoss</a>.
    Optimizer and scheduler references:
    <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html">AdamW</a> and
    <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html">ReduceLROnPlateau</a>.</p>
    </body></html>'''
    (ctx.out / "tuning_report.html").write_text(report_html, encoding="utf-8")
    return comparison
