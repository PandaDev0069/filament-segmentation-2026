"""Build a self-contained tuning notebook without editing the baseline notebook."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import textwrap

import nbformat
from build_normalized_unet_notebook import sources

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "solar-filament-normalized-three-level-unet-tuned.ipynb"


def tuning_sources():
    constants, helpers, implementation = sources()
    tuning = (ROOT / "normalized_unet_tuning.py").read_text(encoding="utf-8")
    constants += f"TUNING_IMPLEMENTATION_SHA256 = {hashlib.sha256(tuning.encode()).hexdigest()!r}\n"
    return constants, helpers, implementation, tuning


def load_namespace():
    constants, helpers, implementation, tuning = tuning_sources()
    ns = {"__name__": "normalized_unet_tuning_notebook"}
    for source in (implementation, constants, helpers, tuning):
        exec(compile(source, "embedded_tuning", "exec"), ns)
    return ns


def build():
    constants, helpers, implementation, tuning = tuning_sources()
    cells = []

    def md(text):
        cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip()))

    def code(text, tag):
        cells.append(nbformat.v4.new_code_cell(textwrap.dedent(text).strip(), metadata={"tags": [tag]}))

    md('''
    # Solar filaments: fine-tune the normalized three-level U-Net

    This companion preserves the completed baseline notebook and its epoch-9 checkpoint.
    The **same 562 training / 145 validation physical images**, date-group split, native
    2048 × 2048 inputs, one-channel normalization, 8/16/32/64 architecture and original
    independent annotator masks are retained. No test images are accessed.

    **Search:** four warm-start trials vary learning rate, AdamW weight decay, BCE positive
    weight, Dice/BCE mixing and gradient accumulation. All start from the same best weights,
    with fresh optimizer state and identical seeded image/augmentation schedules. One full
    epoch per pilot; promote the top two to three total fine-tuning epochs. These eight
    full training epochs are a bounded search, not proof of global optimality.

    **Selection:** log both image-balanced PQ and Dice every epoch; select raw checkpoints
    by PQ at threshold 0.5 without cleanup. Include the unchanged baseline as a candidate.
    Then search the same thresholds and minimum component areas for original and selected
    weights. Apply cleanup to predictions only; keep every original GT instance intact.

    **Interpretation:** the existing validation set selects all settings. Report gains as
    validation improvements, not independent test or leaderboard performance. A fresh
    holdout or grouped cross-validation would be needed for that claim.

    **Execution defaults to smoke mode**, using two training and two validation images.
    Smoke scores only verify execution and do not demonstrate model improvement.
    The larger search described above is available for a later, explicitly chosen full run.

    Run with the project's CUDA `.venv` kernel. Embedded code is self-contained, but the
    completed baseline output directory (checkpoint, manifests, prepared images and masks)
    must be supplied when moving this notebook elsewhere. All new outputs go to a sibling
    directory; the baseline stays unchanged. Dependencies match the baseline notebook.
    ''')
    code('''
    import os
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

    MODE = os.environ.get("FILAMENT_TUNE_MODE", "smoke")
    DATASET_OVERRIDE = None
    BASELINE_OVERRIDE = os.environ.get("FILAMENT_TUNE_BASELINE")
    OUTPUT_OVERRIDE = os.environ.get("FILAMENT_TUNE_OUTPUT")
    SEED = 42
    OBJECTIVE = "pq"  # alternative: "pixel_dice"
    PILOT_EPOCHS = 1
    FINALIST_EPOCHS = 3
    FINALISTS = 2
    WORKERS = 4
    THRESHOLDS = (.35, .4, .45, .5, .55, .6, .65, .7)
    MIN_AREAS = (0, 64, 128, 209, 350)
    assert MODE in ("full", "smoke")
    ''', "settings")
    code(implementation + "\n" + constants + "\n" + helpers + "\n" + tuning, "embedded-implementation")
    md('''
    ## Verify input provenance and freeze the search

    Prepared input hashes, annotation identity, preprocessing signature and checkpoint
    completion hash must agree. Reuse images and annotator targets read-only. `MODE="smoke"`
    uses two training and two validation images in its own output folder; those scores
    verify execution only. Full mode uses all 707 annotated physical images.

    `DEFAULT_TRIALS` below is editable before starting a new output directory. Changing
    the search configuration or implementation requires a new directory. Interrupted
    trials resume their own model, optimizer, scheduler and scaler state.
    ''')
    code('''
    data_root = discover_dataset(DATASET_OVERRIDE)
    baseline_root = (Path(BASELINE_OVERRIDE) if BASELINE_OVERRIDE else
                     data_root.parent / "Final/processed_images/normalized_unet_full")
    output_root = (Path(OUTPUT_OVERRIDE) if OUTPUT_OVERRIDE else
                   baseline_root.parent / ("normalized_unet_tuned_" + MODE))
    display(pd.DataFrame(DEFAULT_TRIALS))
    ctx = prepare_tuning(data_root, baseline_root, output_root,
        trials=DEFAULT_TRIALS, seed=SEED, objective=OBJECTIVE,
        pilot_epochs=PILOT_EPOCHS, finalist_epochs=FINALIST_EPOCHS,
        finalists=FINALISTS, workers=WORKERS, smoke=MODE == "smoke")
    display(pd.Series(ctx.plan))
    print("CUDA:", torch.cuda.is_available(), "| Python:", sys.executable)
    print("New output:", ctx.out)
    ''', "preflight")
    md('''
    ## Fine-tune and select raw checkpoints

    Watch `tuning.log` and `trials/*/history.csv` for live progress. Every pilot sees all
    training images. The two promoted trials continue their own states, for three total
    epochs each. A plateau halves the learning rate before the next epoch. Loss is
    computed in float32, gradients are clipped, and a short final accumulation group uses
    its actual size. `selected_raw.pt` contains the chosen weights before calibration.
    ''')
    code('''
    leaderboard = run_tuning_search(ctx)
    display(leaderboard[["name", "epoch", "pq", "pixel_dice", "learning_rate",
                         "weight_decay", "positive_weight", "dice_weight", "accumulation"]])
    ''', "training-search")
    md('''
    ## Calibrate predictions and compare fairly

    Eight probability thresholds × five whole-component minimum areas for **each** of
    the original and selected models. Both alternatives get the same calibration budget.
    Connected components use 8-connectivity; matching uses the exact baseline one-to-one
    **IoU > 0.5** rule, including independent overlapping annotations. Each physical image
    has equal weight after averaging its annotators. No radius/span clipping or GT cleanup.
    ''')
    code('''
    grid, result = calibrate_tuning(ctx, THRESHOLDS, MIN_AREAS)
    comparison = write_tuning_report(ctx, leaderboard, grid, result)
    display(comparison.round(6))
    display(pd.Series(result))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    baseline_scores = pd.read_csv(ctx.out / "evaluation/baseline_raw_summary.csv").iloc[0]
    for axis, metric, label in zip(axes, ("pq", "pixel_dice"), ("Validation PQ", "Validation Dice")):
        for trial in ctx.plan["trials"]:
            history = pd.read_csv(ctx.out / "trials" / trial["name"] / "history.csv")
            axis.plot(history.epoch, history[metric], marker="o", label=trial["name"])
        axis.axhline(baseline_scores[metric], color="black", linestyle="--", label="Original epoch 9")
        axis.set(xlabel="Fine-tuning epoch", ylabel=label, xticks=range(1, FINALIST_EPOCHS + 1))
        axis.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ctx.out / "tuning_history.png", dpi=160, bbox_inches="tight")
    plt.show()
    print("Report:", ctx.out / "tuning_report.html")
    print("Selected weights and inference settings:", ctx.out / "best_tuned.pt")
    ''', "calibration-and-report")
    md('''
    ## Use the selected checkpoint

    `best_tuned.pt` bundles `model`, `base_channels`, `threshold`, `min_area`, source trial
    and provenance. Load with `torch.load(..., weights_only=True)`, construct
    `ThreeLevelUNet(state["base_channels"])`, load `state["model"]`, and pass the **same
    normalized uint8 image** to `predict_tuned(model, image, state["threshold"],
    state["min_area"], device)`. It returns probabilities and the cleaned binary mask.
    Inference takes no annotation input. Preserve the frozen preprocessing for new images.

    Technical references: [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.BCEWithLogitsLoss.html),
    [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html),
    [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
    ''')
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (CUDA project .venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}})
    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


def execute(mode):
    import asyncio
    from nbclient import NotebookClient
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.environ["FILAMENT_TUNE_MODE"] = mode
    output_root = ROOT / "processed_images" / ("normalized_unet_tuned_" + mode)
    kernel_root = output_root / "jupyter"
    kernel = kernel_root / "kernels/filament-tuning-python"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Filament tuning Python", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    destination = NOTEBOOK_PATH if mode == "full" else output_root / "smoke-executed.ipynb"

    def save(**kwargs):
        nbformat.write(nb, destination)
        print("Saved executed cell", kwargs.get("cell_index"), flush=True)

    try:
        NotebookClient(nb, timeout=None, kernel_name="filament-tuning-python",
            resources={"metadata": {"path": str(ROOT)}}, on_cell_executed=save).execute()
    finally:
        nbformat.write(nb, destination)
    print("Executed notebook:", destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", choices=("smoke", "full"))
    args = parser.parse_args()
    if not NOTEBOOK_PATH.exists() or not args.execute:
        print("Built:", build())
    if args.execute:
        execute(args.execute)
