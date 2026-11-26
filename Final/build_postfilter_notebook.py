"""Build the self-contained combined-condition experiment from frozen reference helpers."""
from pathlib import Path
import ast
import json
import sys
import textwrap

ROOT = Path(__file__).resolve().parent


def notebook_sources():
    reference = json.loads((ROOT / "solar-filament-all-707-evaluation.ipynb").read_text(encoding="utf-8"))
    preprocessing = json.loads((ROOT / "solar-filament-pre-processing.ipynb").read_text(encoding="utf-8"))
    reference_source = "".join(reference["cells"][1]["source"])
    stage_source = "".join(preprocessing["cells"][8]["source"]) + "\n" + "".join(preprocessing["cells"][10]["source"])
    experiment_source = (ROOT / "postfilter_experiment.py").read_text(encoding="utf-8")
    return reference_source + "\n" + stage_source, experiment_source


def load_namespace():
    reference_source, experiment_source = notebook_sources()
    namespace = {"__REFERENCE_SOURCE__": reference_source, "__EXPERIMENT_SOURCE__": experiment_source}
    exec(compile(reference_source, "reference_helpers", "exec"), namespace)
    exec(compile(experiment_source, "postfilter_experiment.py", "exec"), namespace)
    return namespace


def build():
    import nbformat
    reference_source, experiment_source = notebook_sources()
    cells = []
    def md(value):
        cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(value).strip()))
    def code(value, tags=None):
        cells.append(nbformat.v4.new_code_cell(textwrap.dedent(value).strip(), metadata={"tags": tags or []}))
    md("""
    # Solar filaments: apply all final conditions after the best image filters

    This new experiment uses the **best values before the bilateral experiment**.
    **No bilateral filter is used.** All size and solar-boundary conditions are
    tested **together on whole connected components, after every image filter**.
    There are no size-only or boundary-only branches.

    **Image sequence:** original → disk mask → 3 × 3 median → radial correction →
    degree-3 polynomial background correction → best CLAHE (1.0, 4 × 4) → best
    normalization (5, 99.5) → signed 3 × 3 Laplacian → adaptive threshold → optional
    closing → **all final conditions at once**.

    **Combined conditions:** area 209–35,251 pixels; longest bounding-box side ≤ 850
    pixels; every pixel strictly inside R − max(8 pixels, 2% of R). Reject an entire
    component if any rule fails. Geometry is measured before rejection; components
    are never rescued by clipping away their outside pixels.

    Evaluate **all 707 physical images**, **1,154 original annotation sets**, and
    **8,199 original filament instances** on the native **2048 × 2048** grid. Rank
    the top/worst 10 by final PQ averaged across an image's annotators. Image-stage
    figures use the preprocessing notebook's **18 × 11 inches**; large two-panel
    comparisons use **18 × 10.8 inches**. Full HTML uses two large 1024-pixel
    previews with links to the native images. Resizing is for display only.

    Run in order. Reuses the existing preprocessing and all-707 caches, checks their
    provenance, checkpoints every image, and embeds all helper code here. It does
    not modify the original notebooks or rerun filter selection. Dependencies:
    `numpy opencv-python pandas matplotlib pillow pycocotools scipy IPython`.
    """)
    md("""
    ## 1. Exact reference helpers and experiment implementation

    Instance metrics use original annotation instances separately for each annotator:
    one-to-one matching at **IoU > 0.5**, maximum match count then maximum summed IoU.
    PQ = ΣIoU / (TP + 0.5 FP + 0.5 FN), SQ = ΣIoU / TP, RQ = TP / (TP + 0.5 FP + 0.5 FN).
    Pixel metrics use each annotator's unmodified union mask on the entire native grid.
    All-empty pixel IoU/Dice = 1; empty-instance PQ/SQ/RQ = 0; undefined precision/recall
    is NaN and is omitted only from that metric's mean. Primary means first average
    annotators within an image, then weight every physical image equally.
    """)
    code(reference_source, ["full-eval-definitions"])
    code("__REFERENCE_SOURCE__ = " + repr(reference_source) + "\n__EXPERIMENT_SOURCE__ = " + repr(experiment_source) + "\n" + experiment_source,
         ["postfilter-definitions"])
    code("""
    DATASET_OVERRIDE = None
    CACHE_OVERRIDE = None
    OUTPUT_OVERRIDE = None  # defaults to processed_images/solar_preprocessed/postfilter_all_707
    WORKERS = min(6, os.cpu_count() or 1)
    plt.rcParams["figure.dpi"] = 120
    experiment = PostfilterExperiment(DATASET_OVERRIDE, CACHE_OVERRIDE, OUTPUT_OVERRIDE, WORKERS)
    display(experiment.inventory.groupby(["split", "annotator_count"]).agg(
        images=("image", "size"), original_gt_instances=("gt_instances", "sum")).reset_index())
    display(pd.DataFrame([{
        "CLAHE clip": experiment.cfg["clahe_clip_limit"],
        "CLAHE grid": str(experiment.cfg["clahe_grid"]),
        "normalization": str(experiment.cfg["post_clahe_normalization_percentiles"]),
        "min area px": experiment.cfg["annotation_area_filter"]["minimum_candidate_area_px"],
        "max area px": experiment.cfg["annotation_area_filter"]["maximum_candidate_area_px"],
        "max span px": experiment.cfg["annotation_area_filter"]["maximum_candidate_bbox_span_px"],
        "bilateral": False,
    }]))
    print("Output:", experiment.out)
    """)
    md("""
    ## 2. Run and score all 707 images

    Compare the original preprocessing candidates, the best pre-bilateral image
    filters before final conditions, and the same candidates after **all conditions
    together**. The before branch has no preliminary component-size rejection.

    Size limits stay frozen from the original training split. No GT is filtered,
    clipped to the disk, merged across annotators, or used to alter predictions.
    A per-image control also verifies whether the new final mask reproduces the
    earlier all-707 final output. Any missing image, failed provenance check,
    mismatched shape, or incomplete evaluation stops reporting.
    """)
    code("experiment.run()\ndisplay(Markdown(experiment.conclusion()))")
    md("## 3. Proper metrics across every image and original annotator")
    code("""
    for title, frame in [
        ("Image-balanced means: all 707", experiment.overall),
        ("Frozen train/validation split", experiment.by_split),
        ("One, two, or three annotation sets per image", experiment.by_cohort),
        ("Secondary pooled counts across annotation views", experiment.pooled),
    ]:
        display(Markdown("### " + title))
        display(frame.round(4))
    display(Markdown("### Per-annotator metrics (all 3,462 rows saved to CSV)"))
    display(experiment.metrics.head(18).round(4))
    """)
    md("""
    ## 4. Comparison charts and rejection trade-offs

    Show image-balanced PQ/SQ/RQ and pixel scores, paired before/after changes,
    train/validation and annotation cohorts, and rejected components versus lost true
    filament pixels. A condition's removal count can overlap with other reasons;
    the total removal count counts each component once.
    """)
    code("experiment.charts()")
    md("## 5. All filter stages at the original preprocessing figure size")
    code("""
    for source in [experiment.best10.iloc[0].source, experiment.worst10.iloc[0].source]:
        experiment.show_stages(source)
    """)
    md("""
    ## 6. Top 10 — final image-mean PQ

    Stable ties: final Dice descending, then filename. Both panels use the native
    grid and the preprocessing notebook's large two-panel figure size. Complete
    original annotator masks and TP/FP/TN/FN maps appear below each comparison.
    """)
    code("""
    experiment.show_ranked(experiment.best10, "Top 10")
    """)
    code("""
    display(HTML(experiment.gallery_css() + '<div class="postexp">' + ''.join(
        experiment.gallery_section(source, experiment.cache.parents[1], "top-" + str(i))
        for i, source in enumerate(experiment.best10.source, 1)) + '</div>'))
    """)
    md("""
    ## 7. Worst 10 — final image-mean PQ

    Stable ties: final Dice ascending, then filename. Ranking uses all 707 images
    before selecting examples; these 10 are not a separate evaluation subset.
    """)
    code("experiment.show_ranked(experiment.worst10, " + repr("Worst 10") + ")")
    code("""
    display(HTML(experiment.gallery_css() + '<div class="postexp">' + ''.join(
        experiment.gallery_section(source, experiment.cache.parents[1], "worst-" + str(i))
        for i, source in enumerate(experiment.worst10.source, 1)) + '</div>'))
    """)
    md("""
    ## 8. Full-view HTML: every image, every annotator

    Export a report with metrics, charts and top/worst 10; an all-707 single page;
    and 29 smaller gallery pages. Each contains embedded previews that work offline,
    large two-column comparisons, each original annotation set, and before/after
    TP/FP/TN/FN maps with exact native-grid counts. Search by filename on the all-707
    page. Click any image for its native 2048 × 2048 view. Keep the existing
    `evaluation_707` cache alongside the new folder for native reference links.
    """)
    code("""
    report_path, full_gallery_path = experiment.export_html()
    base = experiment.cache.parents[1]
    for title, path in [("Metrics, charts and top/worst 10", report_path), ("All 707 full-image comparisons", full_gallery_path)]:
        relative = os.path.relpath(path, base).replace(os.sep, "/")
        display(Markdown(f"[{title}]({relative})"))
    display(Markdown(experiment.conclusion()))
    display(pd.DataFrame([seg_read_json(experiment.out / "completion.json")]))
    """)
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}})
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"cell_{index}")
    path = ROOT / "solar-filament-post-filter-conditions-707.ipynb"
    nbformat.write(notebook, path)
    print(path)
    return path


if __name__ == "__main__":
    build()
