# Supplement B · How the reported effects were identified

The [Japanese manuscript](filaments_ja.pdf) describes the experiments. This supplement separates the statistical unit of inference, the interventions and the evidence for each transition. Identifiers refer to the [experiment registry](../research_data/experiment_registry.csv). All scores below are estimates on the named subsets. The numbered references follow the paper.

## What changes when instance boundaries matter?

Each physical observation has one or more independent lists of annotated objects. For pixel Dice, take the union of objects within a single list. For instance evaluation, retain each object separately. For a predicted region P and a reference G, the intersection I and union U give IoU = I/U. The local U-Net evaluation permits edges only when IoU exceeds 0.5. It maximizes the number of disjoint matches and then the sum of their overlaps. With m matches, p predictions and g references, the definitions for nonempty denominators are

|Quantity|Calculation|Question|
|---|---|---|
|Pixel Dice|2I / (area of P + area of G), after union within each list|How well is foreground covered?|
|Precision|m / p|How many predicted objects have a partner?|
|Recall|m / g|How many reference objects have a partner?|
|SQ|sum of matched IoU / m|How similar are the paired masks?|
|RQ|2m / (p + g)|How often do the object lists agree?|
|PQ|2 × sum of matched IoU / (p + g)|How well do the two dimensions agree together?|

The no-match case gives zero PQ. A conditional mean with zero pairs has no independent shape interpretation. For local summaries calculate per annotation first, then average by physical image, then across images. Multiplying averages of SQ and RQ generally fails to reproduce mean PQ. The historical detector and hybrid analyses instead pool counts. The organizer example [7] sums all pairs above its threshold. Its behavior can differ for overlapping masks. Submission scores are quoted directly, without reverse engineering a hidden implementation.

### A worked example on one observation

For view 050103-20121007131134Ch, W4F covers 264 pixels of a 267-pixel object and adds 307 outside it. The prediction area is 571. Its IoU is 264/574 = 0.460 and its Dice is 528/838 = 0.630. This last number describes the small pair alone. Across this view, the other two pairs have IoU near 0.746 and 0.666. Two of three instances match in each direction, giving SQ 0.7061, RQ 0.6667 and PQ 0.4708. The full-view foreground Dice is 0.8247. Annotator 050101 drew five instances on this observation and the same prediction has three matches for that view. The slides show which reference is being used. The raw per-object numerators are in [roi_metrics.json](../research_data/roi_metrics.json).

## What did the successive changes accomplish?

**Detection and instance validity.** Y7 and Y8 used connected components of the union with minimum area 80 and confidence 0.45 and 0.20. Y9 and Y10 used 0.20 with hysteresis bounds 0.50 and 0.90, mean probability at least 0.75 and minimum area 200. Y12 used detector confidence 0.10 with the same stated hysteresis bounds. Recorded training durations were 28, 10, 20, 41 and 29 epochs respectively. Their 122 report-view IDs matched. Architecture, training and preprocessing changed. These runs cannot isolate the effect of hysteresis. The highest local result of those five was Y9, for which no matching original submission was found. Its unchanged recovered file later scored 0.34 public and 0.32 private (59817890).

**Hybrid stability.** The two final recipes use different candidate sets and area floors. H2 selected dense_0.35 with quality cutoff 0.25 and area 180. H3 selected avg_close_0.35 with the same cutoff and area 40. Both used ResNet34 and EfficientNetV2-S backbones. Earlier instability, different training lengths and the quality model all matter. Recovered v3 report tables aligned on the same 93 physical images, 79 days and 153 views. Totals changed from TP/FP/FN 645/287/434 to 650/263/429. The resulting pooled difference was +0.0120. A new paired day bootstrap gave a descriptive 95% interval [0.0025, 0.0213]. The original historical estimate differs slightly due to resampling. The public result stayed 0.36, and the private result fell by 0.01 at displayed precision. The report set had already influenced development.

**Selection and replay.** The follow-on SAM and box experiments used the calibration group of 82 images. In the box branch 0.446056 minus 0.442709 is about 0.00335, below the configured gain of 0.01. SAM also failed the rule. The retained H3 bytes were submitted three times. The comparison estimates the decision under the selection rule. It cannot establish the test score of either rejected branch.

**Full-disk segmentation.** U selected epoch 9 of 13 by validation Dice. It used an initial learning rate of 0.001, positive weight 20 and accumulation over four steps. At fixed threshold 0.50 and no area limit the four tuning trials give the following local results.

|Configuration|Learning rate|Weight decay|Positive weight|Dice weight|Accumulation|Selected epoch|PQ|
|---|---:|---:|---:|---:|---:|---:|---:|
|Low rate|0.0001|0.0001|20|0.5|4|2|0.1780|
|Medium rate|0.0003|0.0001|20|0.5|4|1|0.1449|
|Precision loss|0.0001|0.0001|5|0.7|4|3|0.1831|
|Regularized|0.0001|0.001|10|0.7|8|1|0.1652|

At threshold 0.70 and an area floor of 350 the original weights already gave 0.2662. The tuned weights at 0.55 and area 350 gave 0.2771. Reported gain depends heavily on which baseline is fixed. The later model M started at the tuned weights, treated the original, CLAHE and normalized images as separate training examples, and used a single normalized channel at inference. Its predictions at the chosen reference settings reproduce W8R. Count that observation only once.

**Width and candidate quality.** A 30,777-parameter model selected epoch 96 from a staged 100-epoch history. Final training used annotator means, positive weight 5, Dice weight 0.7, accumulation 8, initial rate 0.001 and a warmup/cosine schedule. The width-8 model used 122,321 parameters, accumulation 4 and rate 0.0001 in the multiview stage. Width refers to the first feature block. Both accepted one input channel. For the classifier, the five folds separated observing days. The underlying probability maps on those folds came from a segmenter trained on the training data. This distinction limits what can be inferred about generalization.

|Paired change on 145 images|Mean PQ change|Day bootstrap 95% interval|Improved / worse / tied|
|---|---:|---|---|
|C → U|+0.0331|[0.0207, 0.0456]|92 / 47 / 6|
|W4R → W4P|+0.0145|[0.0042, 0.0247]|76 / 63 / 6|
|W4P → W4F|+0.0440|[0.0333, 0.0555]|115 / 24 / 6|
|W4R → W4F|+0.0585|[0.0439, 0.0737]|108 / 31 / 6|
|W8R → W8P|+0.0304|[0.0164, 0.0447]|95 / 43 / 7|
|W8P → W8F|+0.0339|[0.0235, 0.0442]|92 / 23 / 30|
|W8R → W8F|+0.0643|[0.0500, 0.0791]|112 / 25 / 8|
|W8F → W4F|+0.0034|[−0.0085, 0.0159]|71 / 68 / 6|

Same-day images travel together in each of 10,000 draws. Each replicate recomputes its image-weighted mean. The [contrast table](../research_data/paired_by_date.csv) also includes pixel Dice and the three structure conditions. The R/P/F contrasts combine changes to foreground thresholds, grouping, area and filtering. In particular the P-to-F contrast also changes the area floor. The intervals reflect sampling variation on these observations. No model was refitted within a draw.

## Separating prediction from attribution

The [late verification table](../research_data/late_verification.csv) links full file hashes, model and estimator hashes, exact settings and official CLI receipts. All four files covered 180 input images during inference. They contain 179, 177, 179 and 178 images with at least one predicted mask for W4R, W4F, W8R and W8F respectively. A file with no row for an empty image is distinct from omitted inference. All four were scored. No ground truth was available for choosing test illustrations. Slide 30 was selected for disagreement between submitted outputs. Its colors encode predictions alone.

## Completed local follow-up

The [full ledger](../local_evaluation/results.csv) covers 26 further official scores. The local experiment IDs and prediction CSV stems agree. For each width G uses the same probability map, grouping radius, cutoff and minimum size as F. Every retained mask is present in its source candidate list on both validation and test. Under this control, filtering removes true matches at both widths. Comparing width-8 R with F instead shows 17 additional matches because R starts with a different list.

|Control|Change in mean PQ|Date bootstrap 95% interval|Change in matches|Change in false detections|Private scores|
|---|---:|---|---:|---:|---|
|W4G to W4F|+0.09521|[0.08222, 0.10902]|−89|−1,652|0.20 → 0.28|
|W8G to W8F|+0.10457|[0.09179, 0.11771]|−57|−1,797|0.20 → 0.27|
|E4CC to E4|+0.03342|[0.02267, 0.04395]|+51|−605|0.13 → 0.17|
|E4 to E5|+0.00098|[−0.00004, 0.00225]|+8|−5|0.17 → 0.17|
|E5 to E6|+0.06015|[0.04955, 0.07085]|−106|−1,932|0.17 → 0.22|

Counts sum 249 annotation records. Intervals in this follow-up use the [paired bootstrap](../local_evaluation/paired.csv), 10,000 draws and seed 20261214. The previous analysis used seed 20261213. The [structure audit](../local_evaluation/structure_recalculation.csv) recomputed 1,743 records from instance labels. E4 used two additional training epochs from the last complete state. E6 used only designated calibration dates to fit and choose the cutoff. Its 0.22 private score tied the simpler calibrated U. The two experiments trained on different numbers of images.

### Hybrid replay on the same report observations

The [additional intervals](../local_evaluation/hybrid_intervals.csv) pair 79 observation dates and re-pool matched overlap and counts for each draw. H5, the five-epoch full-data baseline, trailed H2 by 0.09173 [−0.11268, −0.07095]. For the single-member replay the difference was −0.00780 [−0.01768, 0.00168]. The dense mean selected in the component-tree study differed by +0.00215 [−0.00641, 0.01159]. Relative to H2 the single member lost 17 matches and removed one false detection. The dense average gained 48 matches with 72 more false detections. Their private scores both equaled the original 0.35 at displayed precision. The single member requires half as many dense tile evaluations as the two-member mean. This count excludes preprocessing, quality assessment and export. It is not a wall-clock benchmark.

[Protocol and eligibility](../local_evaluation/README.md) record preprocessing, compatibility changes, false starts, limitations, preserved checkpoints, unscored diagnostics and submission provenance.

## Next controlled experiment

Reserve observation dates before threshold selection, keeping closely related images together. Train each upstream segmenter without seeing its out-of-fold cases. Repeat the fixed-list comparison below with fully out-of-fold upstream predictions and a held-out date set. Repeat across initialization seeds, stratify by apparent size and distance to the limb, and count split and merge errors independently of foreground overlap. The independent-date and repeated-seed components remain prospective.

