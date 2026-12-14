# Full-run memo: normalized three-level U-Net

Reviewed **26 November 2026 (Asia/Tokyo)**. Experiment: [solar-filament-normalized-three-level-unet.ipynb](solar-filament-normalized-three-level-unet.ipynb). Results: [full comparison report](processed_images/normalized_unet_full/comparison_report.html).

The U-Net improves foreground segmentation over candidates after all filter conditions. Validation Dice increases **0.4829 → 0.5669 (+8.40 percentage points)** and PQ increases **0.1247 → 0.1579 (+3.31 points)**. The strongest gain is recall. Filament instance quality remains the main weakness: many unmatched predicted components are tiny, and better pixel overlap does not consistently produce better instance matching.

**Completion and evaluation scope.** The completed run covers **707 physical images, 1,154 annotator views and 8,199 original annotation instances**. All images originate inside the annotated `train` folder: 562 physical images for training and 145 for validation, with observation dates separated between partitions. No test-set or leaderboard result is included.

I checked 2,308 per-annotator metric rows, with no duplicate image/annotator/method combinations; 707 prediction journals; and 707 binary masks plus 707 probability images. Every journal names the experiment and selected checkpoint consistently. The checkpoint file hash agrees with both completion records. All **707 filtered candidate masks** reproduce the reference pipeline pixel for pixel.

## Validation results

These are the saved **image-balanced means**: score each annotator separately, average annotators within an image, then average physical images equally. Differences below are percentage points on a 0–100 scale.

| Metric | Candidates after all conditions | U-Net | Change, points |
|---|---:|---:|---:|
| Pixel Dice | 0.4829 | **0.5669** | **+8.40** |
| Pixel IoU | 0.3296 | **0.4067** | **+7.71** |
| Pixel precision | 0.5395 | 0.5522 | +1.27 |
| Pixel recall | 0.5101 | **0.6494** | **+13.92** |
| PQ | 0.1247 | **0.1579** | **+3.31** |
| SQ | 0.5779 | 0.5903 | +1.24 |
| RQ | 0.1925 | 0.2479 | +5.53 |
| Instance precision | 0.1418 | 0.1704 | +2.86 |
| Instance recall | 0.3817 | **0.5202** | **+13.86** |

The improvement comes mainly from recovering more foreground and more annotated instances. Precision changes much less than recall. Instance recognition is still difficult: mean instance precision is only **0.1704**, and mean instance recall is **0.5202**.

Across the **249 validation annotation views**, matched instances increase **689 → 963**, missed instances decrease **1,163 → 889**, and unmatched predicted instances decrease slightly **4,926 → 4,867**. These are pooled annotation-view counts, not distinct physical filaments or the weighting used for the table above.

Training Dice is **0.5934**, versus validation Dice **0.5669**, a gap of **2.65 points**. Both partitions improve over their candidate baseline. This modest gap is encouraging, but validation selected the checkpoint; it is not an independent final test of generalization.

Source: [summary](processed_images/normalized_unet_full/tables/summary.csv), [per-annotator metrics](processed_images/normalized_unet_full/tables/metrics_per_annotator.csv), [per-image metrics](processed_images/normalized_unet_full/tables/metrics_per_image.csv).

## Checkpoint and training behavior

The model uses one best-normalized image channel and original annotator masks as supervision. Its encoder resolutions are **2048 × 2048 → 1024 × 1024 → 512 × 512**, with a **256 × 256 bottleneck**, channels **8/16/32/64**, and **122,321 parameters**. The frozen image settings include CLAHE clip **1.0**, grid **4 × 4**, and post-CLAHE normalization percentiles **5 / 99.5**. Candidate conditions require area **209–35,251 pixels**, longest bounding-box side **≤850 pixels**, and every pixel strictly inside **R − max(8 pixels, 0.02R)**. U-Net predictions use a fixed **0.5 threshold**, without those candidate component conditions being applied afterward.

Training was configured for 20 epochs and stopped early at **epoch 13**. The selected checkpoint is **epoch 9**, with validation Dice **0.56692349**. Four subsequent epochs failed to improve that value. The learning rate recorded after epoch 12 drops from 0.001 to 0.0005. Recorded epoch durations total **52.36 minutes**, excluding gaps between sessions and preparation/inference.

| Epoch | Training loss | Validation loss | Validation Dice |
|---|---:|---:|---:|
| 1 | 0.6799 | 0.6230 | 0.3191 |
| 5 | 0.3391 | 0.3300 | 0.5379 |
| **9, selected** | **0.2959** | **0.3041** | **0.5669** |
| 12 | 0.2860 | **0.2958** | 0.5545 |
| 13, last | 0.2764 | 0.3017 | 0.5282 |

Lower loss did not guarantee higher Dice at the fixed threshold. Epoch 13 has lower training loss but validation Dice is **3.87 points below epoch 9**. Use [best.pt](processed_images/normalized_unet_full/checkpoints/best.pt), rather than `last.pt`, for this reported result. Checkpoint SHA-256: `c529867d8a8a23eb67e34aae91117038bcebff71eea1a79765786aa9c97c59ff`.

Foreground occupies only **0.3523%** of training pixels on the recorded image/annotator averaging scheme. The BCE positive weight is capped at **20**. This class imbalance is relevant when comparing future losses and thresholds; the present run does not establish which alternative weight would be best.

Source: [training history](processed_images/normalized_unet_full/tables/training_history.csv), [training settings](processed_images/normalized_unet_full/training_settings.json), [training completion](processed_images/normalized_unet_full/training_complete.json).

## Important failure patterns

**Pixel gains are widespread, but instance gains are less consistent.** Among 145 validation images:

- Dice improves on **128 (88.3%)**, falls on 16, and ties on 1.
- PQ improves on **92 (63.4%)**, falls on 47, and ties on 6.
- **37 images** gain Dice while losing PQ.
- Median Dice improves **0.4950 → 0.5850**. Images with PQ zero decrease **11 → 7**.

The checkpoint was selected for Dice. These results do not establish that epoch 9 is the best checkpoint for PQ, because PQ was not logged for every epoch.

**Tiny predicted components are a major source of unmatched instances.** I examined the existing native U-Net masks on all 145 validation images without changing them:

- There are **3,355 distinct predicted components** across these physical images.
- **1,591 (47.4%)** have area below the reference minimum of 209 pixels.
- Those small components contain only **87,964 of 2,353,143 predicted foreground pixels (3.74%)**.
- Across the 249 annotation views, **2,751 of 4,867 unmatched predictions (56.5%)** are below 209 pixels. **Seven matched predictions** are also below that cutoff.
- Only **10 physical predicted components** violate the reference safe-radius condition. None exceeds 35,251 pixels or the 850-pixel bounding-box span limit. Tiny components are therefore a much larger issue than oversized regions or solar-edge violations in these outputs.

This is evidence for testing component cleanup after U-Net. It is **not** a measured score for a newly filtered U-Net. The existing matches show a tradeoff: removing every small component would also discard some valid matches. Original GT masks must remain intact; 18 validation annotation instances themselves have area below 209 pixels.

**Some missed instances already have substantial foreground coverage.** Of 889 unmatched validation GT instances, **133 (15.0%)** have at least 80% of their pixels covered by U-Net foreground, yet still lack an instance match at IoU > 0.5. This indicates an instance delineation problem for that subset, which can include fragmented, merged or incorrectly shaped regions. The statistic alone does not distinguish those causes. Another **216 (24.3%)** have less than 20% foreground coverage and need better detection as well.

**Annotator variation matters.** On the 69 validation images with multiple annotators, U-Net Dice has a mean best-to-worst annotator range of **9.36 points**. Its mean Dice improves in each one-, two- and three-annotator cohort. An unmatched region is an error relative to the particular annotator being scored; these measurements alone do not establish whether it is physically absent from the Sun.

Sources: [paired image comparisons](processed_images/normalized_unet_full/analysis/validation_paired_comparison.csv), [component diagnostics](processed_images/normalized_unet_full/analysis/validation_component_diagnostics.csv), [instance failure diagnostics](processed_images/normalized_unet_full/analysis/validation_instance_failure_diagnostics.csv), [annotator score ranges](processed_images/normalized_unet_full/analysis/validation_annotator_ranges.csv).

## Cases worth revisiting

Scores in this table average each image's annotators, matching the primary evaluation.

| Validation image | Candidate Dice → U-Net Dice | Candidate PQ → U-Net PQ | Point to inspect |
|---|---|---|---|
| `20220104043050Uh.jpeg` | 0.1438 → **0.6473** | 0.0647 → **0.2861** | Largest Dice gain; the comparison shows substantially fewer unmatched regions. |
| `20200105073250Uh.jpeg` | 0.2236 → **0.0000** | 0.0000 → 0.0000 | Complete failure to overlap the annotated foreground; U-Net still predicts elsewhere. |
| `20160401133734Ch.jpeg` | 0.6296 → **0.4800** | 0.3145 → **0.0423** | A strong candidate result deteriorates; inspect excess foreground around thin filaments and additional regions. |
| `20110205082634Lh.jpeg` | 0.3436 → **0.4130** | 0.1325 → **0.0627** | Clear example of better pixel overlap but worse instance PQ. |

The figure below shows one explicitly identified annotator per image. Its panel scores are **for that annotator**, so the last row differs from the image-average table. Green denotes TP, blue FP and red FN. Full native masks were used for scoring; only the display is scaled.

![Selected validation cases](processed_images/normalized_unet_full/analysis/validation_selected_cases.png)

## Inference performance

The completed inference pass used GPU batch size **2**, **8 scoring workers** and **2 loading workers**, with **no CUDA out-of-memory retries**. It finished in **142.68 seconds**. However, **416 images were cached and only 291 were newly inferred**. The reported **4.96 images/second** is mixed cache-and-inference throughput, not a fresh 707-image inference benchmark.

Recorded network forward time is **45.56 seconds**. Scoring/writing job durations sum to **1,039.82 seconds across workers**; these overlapping job durations are neither elapsed wall time nor measured CPU utilization. CPU postprocessing and output writing remain substantial work. The earlier fully recomputed four-image smoke benchmark measured a **2.81×** improvement over serial execution, but that small benchmark should not be treated as a measured full-dataset speedup.

Source: [inference profile](processed_images/normalized_unet_full/tables/inference_profile.json), [earlier smoke benchmark](processed_images/normalized_unet_smoke/inference_benchmark_latest.json).

## Recommended next experiments

1. **Keep epoch 9 as the reproducible baseline.** Preserve the checkpoint, split, normalization and original annotator masks. There is no evidence here that merely extending the same training run improves the selected result.
2. **Evaluate component cleanup on saved U-Net predictions first.** Compare raw output with the original combined area/span/safe-radius conditions, especially the 209-pixel minimum. Report both PQ and Dice, including valid matches lost. Do not silently replace the current result or filter the GT.
3. **Align model selection with the intended metric.** If instance PQ is the objective, log PQ during training and compare checkpoint choices explicitly. Any threshold or cleanup selection on this validation set adds model-selection bias; use a separate holdout or cross-validation for the final estimate.
4. **Target instance delineation and the named regressions.** Investigate the 133 high-coverage unmatched GT instances and the visual cases above before increasing model size. Boundary/separation supervision is a reasonable experiment if inspection confirms merges or fragmentation; it is not yet a demonstrated improvement.

All primary numbers above use the notebook's **one-to-one IoU > 0.5** matching rule and its image-balanced averaging. Undefined precision values are omitted from that metric's mean. Mean PQ is not generally the product of mean SQ and mean RQ. No training, prediction threshold, model weights or primary result tables were changed during this review.
