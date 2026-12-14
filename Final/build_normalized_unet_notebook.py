"""Build a standalone notebook, freezing reference function definitions and settings."""
from pathlib import Path
import ast
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "solar-filament-normalized-three-level-unet.ipynb"

# Preserve existing prepared data/checkpoints for inference-only edits. Reuse the
# v1 fingerprint only when every preparation/training definition is unchanged.
V1_TRAINING_LOGIC_SHA256 = "990bb2600f988111f1a4f8cce83374573bc136dc8dec0d130cdd5da9b04893a9"
V1_IMPLEMENTATION_SHA256 = "0e9a54916f9b8a12feb43f2150e833634099de608dc2d5f7a98d14f7da3502ce"
# Parallel validation produces the same metrics and training state as sequential v2.
# Reuse its identity only for these verified definitions (future edits fall through).
PARALLEL_V2_TRAINING_SHA256 = "1445b24cbc6d89ff748706f6f8ed0774560e82d63308a3d973739697535503e9"
SERIAL_V2_IMPLEMENTATION_SHA256 = "1d4db777f8345b61289827badb6ff756d08a118a9ca9091f5288d3e767460fc6"


def sources():
    reference = json.loads((ROOT / "solar-filament-post-filter-conditions-707.ipynb").read_text(encoding="utf-8"))
    wanted = ["seg_sha256", "seg_load_binary", "seg_decode_gt", "seg_candidates_to_instances",
              "seg_match_instances", "seg_instance_scores", "seg_pixel_scores", "seg_evaluate",
              "robust_unit", "to_uint8", "conservative_closing", "radius_edge_geometry",
              "adaptive_candidates_with_signed_kernel", "normalized_enhanced_from_clahe",
              "prepare_fixed_clahe_input", "apply_clahe_setting", "resize_for_detection", "valid_circle",
              "detect_solar_disk", "radial_correction", "polynomial_correction", "combined_conditions"]
    functions = {}
    for index in (2, 3):
        source = "".join(reference["cells"][index]["source"])
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                functions[node.name] = ast.get_source_segment(source, node)
    if set(functions) != set(wanted):
        raise RuntimeError("Reference function definitions are incomplete.")
    # Select only function definitions as data; do not run the original notebooks.
    helpers = "\n\n".join(functions[name] for name in wanted)
    implementation = (ROOT / "normalized_unet_pipeline.py").read_text(encoding="utf-8")
    training_definitions = []
    for node in ast.parse(implementation).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SCORE_COLUMNS" for t in node.targets):
            break
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            training_definitions.append(ast.get_source_segment(implementation, node))
    training_hash = hashlib.sha256("\n\n".join(training_definitions).encode()).hexdigest()
    runtime_hash = hashlib.sha256(implementation.encode()).hexdigest()
    compatible_hash = {V1_TRAINING_LOGIC_SHA256: V1_IMPLEMENTATION_SHA256,
                       PARALLEL_V2_TRAINING_SHA256: SERIAL_V2_IMPLEMENTATION_SHA256}.get(training_hash, runtime_hash)
    config = json.loads((ROOT / "processed_images/solar_preprocessed/postfilter_all_707/experiment_config.json").read_text())["parameters"]
    constants = ("ANNOTATION_NAME = 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'\n"
                 "PIPELINE_VERSION = 'best-normalized-three-level-unet-v1'\n"
                 f"REFERENCE_HELPERS_SHA256 = {hashlib.sha256(helpers.encode()).hexdigest()!r}\n"
                 f"IMPLEMENTATION_SHA256 = {compatible_hash!r}\n"
                 f"LEGACY_IMPLEMENTATION_SHA256 = {V1_IMPLEMENTATION_SHA256!r}\n"
                 f"RUNTIME_IMPLEMENTATION_SHA256 = {runtime_hash!r}\n"
                 f"TRAINING_LOGIC_SHA256 = {training_hash!r}\n"
                 f"FILTER_CONFIG = json.loads({json.dumps(config)!r})\n")
    return constants, helpers, implementation


def load_namespace():
    constants, helpers, implementation = sources()
    namespace = {"__name__": "normalized_unet_notebook"}
    exec(compile(implementation, str(ROOT / "normalized_unet_pipeline.py"), "exec"), namespace)
    exec(compile(constants, "frozen_reference_configuration", "exec"), namespace)
    exec(compile(helpers, "exact_reference_functions", "exec"), namespace)
    return namespace


def build(preserve_existing=True):
    import nbformat
    constants, helpers, implementation = sources()
    cells = []

    def md(s):
        cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(s).strip()))

    def code(s, tag):
        cells.append(nbformat.v4.new_code_cell(textwrap.dedent(s).strip(), metadata={"tags": [tag]}))

    md("""
    # Solar filaments: three-view training for the tuned three-level U-Net

    Use **only annotated images inside `train/train_images`**. The frozen
    observation-date split contains **562 training images and 145 validation images**,
    representing 1,154 annotator views across 707 physical images. No test images
    are discovered, loaded, predicted or exported.

    Each 2048 × 2048 training observation supplies three single-channel examples:
    original grayscale, background-corrected CLAHE, and the percentile-normalized
    CLAHE image. The three examples share an original annotator mask. Validation
    and inference each use one normalized image per observation.

    **Architecture:** encoder 2048 x 2048 -> 1024 x 1024 -> 512 x 512 ->
    **256 x 256 bottleneck**, followed by the symmetric decoder and skip connections.
    These are feature-map resolutions, with 8 / 16 / 32 / 64 channels by default.
    Whole images remain native size throughout preparation, training and scoring.

    **Compare:** (1) annotator mask, (2) candidates after every filter condition,
    (3) trained U-Net segmentation. Both prediction methods are scored against each
    original annotator separately. Training and validation results stay separate.

    Run all cells in a **CUDA-enabled PyTorch kernel**. Locally, select the project's
    `.venv` interpreter; the Anaconda default currently has CPU-only PyTorch.
    All filter, training and evaluation code is embedded below: the `.py` files and
    original notebooks are not required when running this notebook elsewhere.
    Dependencies: `torch numpy opencv-python pandas matplotlib pillow pycocotools scipy IPython`.
    Preserve an existing CUDA PyTorch installation.
    """)
    md("""
    ## 1. Settings

    Choose `MODE = "smoke"` for execution checks, or `MODE = "full"` for the full
    dataset. Smoke mode uses two training and two validation observations.
    The default three epochs use the completed precision_loss trial settings.
    The default initialization is the full tuned checkpoint in the project.
    Set WARM_START to its path when running elsewhere, or to None for random
    initialization. Each mode writes its own multiview run directory.
    """)
    code("""
    import os
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

    DATASET_OVERRIDE = None
    REFERENCE_CACHE_OVERRIDE = None  # optional original preprocessing cache; raw-image fallback is included
    OUTPUT_OVERRIDE = None
    MODE = os.environ.get("FILAMENT_UNET_MODE", "smoke")  # change "smoke" to "full" later
    EPOCHS = int(os.environ.get("FILAMENT_UNET_EPOCHS", "3"))
    WARM_START = "tuned"  # or an explicit checkpoint path, or None for fresh training
    BASE_CHANNELS = 8
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    POSITIVE_WEIGHT = 5.
    DICE_WEIGHT = .70
    ACCUMULATION = 4
    PATIENCE = 4
    WORKERS = 4  # bounded parallel preprocessing; loader uses zero subprocesses on Windows
    VALIDATION_WORKERS = min(8, os.cpu_count() or 1)  # CPU workers scoring PQ between epochs
    INFERENCE_BATCH_SIZE = 2  # native GPU images per forward pass; halves automatically on CUDA OOM
    INFERENCE_WORKERS = min(8, os.cpu_count() or 1)  # CPU scoring and PNG encoding
    INFERENCE_LOADER_WORKERS = 2  # normalized-image prefetch and cache checks
    REUSE_PREDICTIONS = os.environ.get("FILAMENT_UNET_REUSE_PREDICTIONS", "1") != "0"  # False to benchmark
    PREVIEW_COUNT = 4
    RESUME = True
    SEED = 42
    assert MODE in ("full", "smoke") and EPOCHS >= 1
    """, "settings")
    md("""
    ## 2. Embedded implementation and exact reference conditions

    The filter and scoring function bodies below are copied directly from
    `solar-filament-post-filter-conditions-707.ipynb`, including its preprocessing
    helpers. The selected configuration is frozen, with provenance hashes.

    The network branch uses original grayscale pixels for radial and degree-3
    polynomial background correction, pre-CLAHE percentiles 1 / 99.5, CLAHE
    clip 1.0 with a 4 × 4 grid, then normalization at 5 / 99.5. Training uses
    the original, the CLAHE intermediate and the normalized result at native
    resolution. Neither preparation of network pixels nor augmentation blurs an image.

    The historical candidate branch retains median preprocessing before background
    correction and CLAHE. It then applies a signed 3 x 3 eight-neighbor Laplacian -> adaptive threshold
    (20 intervals, 3-sigma span, upper edge, limb margin 2 pixels) -> closing
    (reference setting: off) -> **all component conditions simultaneously**:

    - area **209 through 35,251 pixels**, inclusive;
    - longest bounding-box side **at most 850 pixels**;
    - every pixel strictly inside **R - max(8 pixels, 0.02 R)**.

    Reject an entire 8-connected component if any rule fails; measure it before
    rejection. There is no preliminary area rejection and no bilateral filter.
    Conditions apply to candidates. Original annotation masks remain intact.
    The U-Net uses a 0.55 probability threshold and keeps 8-connected components
    of at least 350 pixels, the settings selected by the completed PQ search.
    """)
    code(implementation, "implementation")
    code(constants + "\n" + helpers, "reference-definitions")
    md("""
    ## 3. Read annotated training sources and preserve the split

    Identical physical images and all of their annotators share one partition.
    Observation dates are also disjoint. When the original cache is available,
    its split and upstream preprocessing provenance must match exactly.
    Otherwise, the same date grouping, seed 42 and 20% validation rule reproduce
    the split from train annotations alone.
    """)
    code("""
    cv2.setNumThreads(1)
    data_root = discover_dataset(DATASET_OVERRIDE)
    reference_cache = discover_reference_cache(data_root, REFERENCE_CACHE_OVERRIDE)
    if OUTPUT_OVERRIDE:
        output_root = Path(OUTPUT_OVERRIDE)
    elif os.name != "nt" and Path("/kaggle/working").is_dir():
        output_root = Path("/kaggle/working") / ("normalized_unet_multiview_" + MODE)
    else:
        output_root = data_root.parent / "Final/processed_images" / ("normalized_unet_multiview_" + MODE)
    initial_checkpoint = WARM_START
    if WARM_START == "tuned":
        tuned_dir = data_root.parent / "Final/processed_images/normalized_unet_tuned_full"
        initial_checkpoint = tuned_dir / "best_tuned.pt"
        if not initial_checkpoint.is_file():
            raise FileNotFoundError("Set WARM_START to the full tuned checkpoint or None for fresh training.")
        tuned_result = json.loads((tuned_dir / "result.json").read_text())
        if tuned_result["smoke"] or seg_sha256(initial_checkpoint) != tuned_result["checkpoint_sha256"]:
            raise ValueError("Expected the completed full tuned checkpoint.")
    experiment = AnnotatedTrainExperiment(data_root, output_root, reference_cache, smoke=MODE == "smoke", multiview=True)
    display(experiment.inventory.groupby("split").agg(
        physical_images=("image", "size"), annotator_views=("annotators", "sum"),
        original_instances=("instances", "sum")).reset_index())
    print("Python:", sys.executable)
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
    print("Output:", experiment.out)
    """, "inventory")
    md("""
    ## 4. Prepare normalized images, complete candidates and original targets

    Reuse lossless corrected floats when their provenance agrees, then recompute
    best CLAHE, normalization and every candidate condition. When the final
    reference masks exist, every recomputed candidate mask must be pixel-identical.
    Without caches, the embedded pipeline starts from the original image.
    Save one native binary union per annotator, preserving the original independent
    instances in COCO for instance evaluation. No annotators are merged together.
    Completed source caches are hash-checked and resumable.
    """)
    code("""
    filter_audit = experiment.prepare(WORKERS)
    display(filter_audit[["image", "reference_identical", "components_before", "components_after",
                          "undersized", "oversized", "excessive_span", "touching_edge_or_outside"]].head())
    print("Training examples per epoch:", 3 * len(experiment.train_records), "| BCE positive weight:", POSITIVE_WEIGHT)
    show_stage_preview(experiment.train_records[0], experiment)
    """, "prepare")
    md("""
    ## 5. Verify the requested native U-Net architecture

    Two padded 3 x 3 convolutions, GroupNorm and ReLU per level; max pooling
    between encoder levels; bilinear upsampling, concatenated skips and two
    convolutions per decoder level; a 1 x 1 output convolution. GroupNorm supports
    microbatch 1. This cell actually forwards a 2048 x 2048 tensor and records the
    feature-map shapes. No resizing or patch-based substitute is used.
    """)
    code("""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and MODE == "full":
        raise RuntimeError("Select the project's CUDA-enabled .venv kernel before full training.")
    probe_model = ThreeLevelUNet(BASE_CHANNELS).to(device)
    display(show_architecture(probe_model, device))
    print("Trainable parameters:", sum(p.numel() for p in probe_model.parameters()))
    del probe_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    """, "architecture")
    md("""
    ## 6. Train using annotator masks

    Each epoch has 1,686 examples from 562 training observations (six examples
    in smoke mode). A seeded rotation by a multiple of 90° and a random mirror
    transform image and target together. Mild gamma and gain jitter apply only
    to image intensities. Each observation cycles annotators across epochs.

    AdamW uses LR 0.0001, weight decay 0.0001 and four-step accumulation. Loss
    is 70% soft Dice + 30% BCE with positive weight 5. Every epoch measures
    image-balanced PQ and Dice on the normalized, unaugmented validation images
    using the exported mask settings. Epoch zero scores the starting weights on
    these same inputs. Select highest PQ among epochs matching or exceeding
    starting Dice, using Dice for ties. Epoch zero remains eligible. Full-run
    validation is a model-selection estimate on the historical date split.

    During validation, `VALIDATION_WORKERS` controls how many images the CPU
    scores concurrently. Each worker measures PQ and Dice against all annotators
    for one image. The training log records the worker count and validation time.
    """)
    code("""
    training_settings = {"epochs": EPOCHS if MODE == "full" else min(EPOCHS, 2),
                         "base_channels": BASE_CHANNELS, "learning_rate": LEARNING_RATE,
                         "weight_decay": WEIGHT_DECAY, "positive_weight": POSITIVE_WEIGHT, "dice_weight": DICE_WEIGHT,
                         "validation_workers": VALIDATION_WORKERS,
                         "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
                         "accumulation": ACCUMULATION, "patience": PATIENCE,
                         "seed": SEED, "amp": True, "resume": RESUME}
    model, history, device = train_unet(experiment, training_settings)
    display(history.round(5))
    plot_history(history, experiment)
    """, "training")
    md("""
    ## 7. Segment all annotated sources and compare against every annotator

    Infer with the best checkpoint on both training and validation images, saving
    a 2048 x 2048 binary output and a 16-bit probability preview for each source.
    Annotator masks are used only for scoring. The candidate and U-Net methods are
    scored against exactly the same, unmodified annotations on the entire image.

    The GPU processes `INFERENCE_BATCH_SIZE` native images per forward pass.
    Separate input workers prefetch normalized images, while `INFERENCE_WORKERS`
    CPU threads encode masks, label components and score original annotators in
    parallel with subsequent GPU batches. Work queues are bounded, and CUDA memory
    exhaustion automatically reduces the batch size. These threads use OpenCV,
    NumPy and SciPy native operations, avoiding Windows notebook process-pickling
    problems. One model owns the GPU. Multiview checkpoints resume within this experiment.

    Cached masks skip inference. To benchmark, set `REUSE_PREDICTIONS = False`.
    `tables/inference_profile.json` records elapsed time, images per second,
    forward-pass time, cached images and worker settings. More workers can help
    until memory bandwidth, disk throughput or GPU computation becomes limiting.

    Pixel metrics: Dice, IoU, precision and recall. Instance metrics: PQ, SQ, RQ,
    precision and recall using 8-connected prediction instances and original COCO
    annotation instances. Matching uses **IoU > 0.5, one-to-one, maximum number of
    valid matches then maximum summed IoU**, exactly as the reference notebook.
    Ground-truth instance overlaps are preserved. A semantic U-Net can merge
    touching filaments; pixel Dice alone does not establish instance quality.

    Report image-balanced means separately for training and validation. Never report
    fitted training images as held-out performance. Annotation is the reference,
    not a third prediction method with an artificial perfect score.
    """)
    code("""
    metrics_per_annotator, metrics_per_image, summary = compare_predictions(
        model, experiment, device, batch_size=INFERENCE_BATCH_SIZE, workers=INFERENCE_WORKERS,
        loader_workers=INFERENCE_LOADER_WORKERS, reuse_predictions=REUSE_PREDICTIONS)
    display(summary[["split", "method", "images", "pixel_dice", "pixel_iou", "pq", "sq", "rq",
                     "pixel_precision", "pixel_recall"]].round(4))
    display(pd.Series(json.loads((experiment.out / "tables/inference_profile.json").read_text()),
                      name="Inference profile"))
    """, "inference-and-metrics")
    md("""
    ## 8. Three-way visual comparison and saved report

    Every preview row shows **annotator | candidates after all conditions | U-Net**
    on the same best-normalized image background. Each annotator has its own row.
    The PNG figures are displayed smaller only for viewing; all masks and metrics
    use native resolution. Saved masks and per-annotator tables cover all sources,
    including images without any predicted filament.
    """)
    code("""
    report_path = comparison_report(experiment, summary, metrics_per_image, history, PREVIEW_COUNT)
    val = summary.loc[summary.split == "val"].set_index("method")
    delta_dice = val.loc["U-Net output", "pixel_dice"] - val.loc["Candidates after all conditions", "pixel_dice"]
    delta_pq = val.loc["U-Net output", "pq"] - val.loc["Candidates after all conditions", "pq"]
    if not experiment.smoke and WARM_START == "tuned":
        scores = val.loc["U-Net output"]
        display(pd.DataFrame({"previous tuned pipeline": [tuned_result["pq"], tuned_result["pixel_dice"]],
                              "multiview pipeline": [scores.pq, scores.pixel_dice]},
                             index=["PQ", "Dice"]).assign(
                                change=lambda f: f["multiview pipeline"] - f["previous tuned pipeline"]))
    label = "SMOKE CHECK (not a full-data result)" if experiment.smoke else "Validation model-selection result"
    display(Markdown(f"**{label}.** Completed {len(history)} training epochs. "
        f"U-Net minus filtered candidates: Dice **{delta_dice:+.4f}**, PQ **{delta_pq:+.4f}**. "
        "These values are computed from the saved predictions, not assumed improvements."))
    print("HTML comparison:", report_path)
    print("Original annotator masks:", experiment.out / "prepared/annotators")
    print("Candidates after all conditions:", experiment.out / "prepared/candidates")
    print("U-Net outputs:", experiment.out / "predictions")
    print("Metrics and training history:", experiment.out / "tables")
    print("Trained checkpoint:", experiment.out / "checkpoints/best.pt")
    """, "comparison-report")
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (CUDA PyTorch required)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "reference_notebooks": ["solar-filament-post-filter-conditions-707.ipynb", "solar-filament-pre-processing.ipynb"],
        "reference_helpers_sha256": hashlib.sha256(helpers.encode()).hexdigest()})
    if preserve_existing and NOTEBOOK_PATH.is_file():
        previous = nbformat.read(NOTEBOOK_PATH, as_version=4)
        generated = {tag: cell for cell in nb.cells for tag in cell.metadata.get("tags", [])}
        sections = {c.source.split(".", 1)[0]: c for c in nb.cells if c.cell_type == "markdown"}
        upgrading = previous.metadata.get("training_recipe") != "three-view-v2"
        for cell in previous.cells:
            tags = cell.metadata.get("tags", [])
            if cell.cell_type == "code" and tags and tags[0] in generated:
                tag = tags[0]
                new_source = generated[tag].source
                if tag == "settings":
                    if not upgrading:
                        existing_names = {n.id for n in ast.walk(ast.parse(cell.source))
                                          if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                        if "VALIDATION_WORKERS" not in existing_names:
                            cell.source += "\n" + next(line for line in new_source.splitlines()
                                                      if line.startswith("VALIDATION_WORKERS ="))
                        continue
                    # Retain location and machine-specific preferences during the recipe upgrade.
                    retained = {"DATASET_OVERRIDE", "REFERENCE_CACHE_OVERRIDE", "WORKERS",
                                "INFERENCE_BATCH_SIZE", "INFERENCE_WORKERS", "INFERENCE_LOADER_WORKERS",
                                "PREVIEW_COUNT", "REUSE_PREDICTIONS", "SEED"}
                    old_values = {n.targets[0].id: ast.get_source_segment(cell.source, n.value)
                                  for n in ast.parse(cell.source).body if isinstance(n, ast.Assign)
                                  and isinstance(n.targets[0], ast.Name) and n.targets[0].id in retained}
                    lines = new_source.splitlines()
                    for n in reversed(ast.parse(new_source).body):
                        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in old_values:
                            name = n.targets[0].id
                            lines[n.lineno-1:n.end_lineno] = [f"{name} = {old_values[name]}"]
                    new_source = "\n".join(lines)
                if upgrading or cell.source != new_source:
                    # Retain historical epoch output for a settings-only addition.
                    validation_only = (not upgrading and tag == "training" and
                        cell.source == "\n".join(line for line in new_source.splitlines()
                                                 if '"validation_workers": VALIDATION_WORKERS' not in line))
                    cell.source = new_source
                    if not validation_only:
                        cell.outputs, cell.execution_count = [], None
            elif cell.cell_type == "markdown":
                prefix = cell.source.split(".", 1)[0]
                if cell.source.startswith("# Solar filaments:"):
                    cell.source = nb.cells[0].source
                elif prefix in sections:
                    cell.source = sections[prefix].source
        previous.metadata["reference_helpers_sha256"] = nb.metadata["reference_helpers_sha256"]
        nb = previous
    nb.metadata["training_recipe"] = "three-view-v2"
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbformat.write(nb, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build()
