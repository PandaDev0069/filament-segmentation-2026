# Counting solar filaments in full-disk H-alpha observations

**Research synthesis and experimental follow-up · 14 December 2026**

[Standard PowerPoint](research_presentation.pptx) · [Narrated PowerPoint](research_presentation_narrated.pptx) · [PDF](research_presentation.pdf) · [Spoken script](narration_script.md) · [Evidence index](evidence_index.md) · [Bibliography](references.bib)

## Abstract

Can a better foreground mask produce a worse inventory of solar filaments? On 37 of 145 matched images the answer was yes. Relative to a classical candidate mask, the full-disk U-Net increased mean pixel Dice from 0.4829 to 0.5669 and mean panoptic quality (PQ) from 0.1247 to 0.1579. Individual images often behaved differently from the mean. Narrow gaps split a single structure. A thin bridge could make two structures share one identity.

We used frozen candidates to isolate the effect of a learned selector. At widths four and eight, selection improved image-mean PQ by 0.0952 and 0.1046, respectively, at the cost of 89 and 57 correct matches over 249 annotation records. Late private scores moved from 0.20 to 0.28 and from 0.20 to 0.27. In a separate interrupted experiment completed for this review, learned pixel links improved PQ by 0.0334 on the same trained weights. Endpoint reconnection had little average effect. The results support reporting object counts, pixel coverage and missed matches together.

## Scientific motivation and related work

In H-alpha observations a long, dark structure can change width, fade and reappear. A catalog that stores one record per filament must decide which fragments belong together. In these data, observers can also disagree on the extent and number of structures. The [MAGFiLO paper](https://pubmed.ncbi.nlm.nih.gov/39333537/) describes the source annotations [1]. This work concerns segmentation against those annotations. It does not infer magnetic properties, identify eruptions or evaluate forecasts.

The project combined two approaches. The image-processing path used the disk geometry and brightness corrections described by [Yuan, chapter 2](https://digitalcommons.njit.edu/dissertations/269/) [8] as design references. The learning path used a compact [U-Net](https://arxiv.org/abs/1505.04597) [2] with high-resolution skip features. We tested centerline supervision and an instance-level variant of [clDice](https://arxiv.org/abs/2003.07311) [4] because thin structures are sensitive to gaps. The parallel detector and hybrid experiments tested alternative ways of proposing instances and refining crops, including [SAM 2](https://arxiv.org/abs/2408.00714) [5]. We use the decomposition of [panoptic quality](https://arxiv.org/abs/1801.00868) [3] to separate mask agreement from object recognition.

## Observations and experimental units

The competition distribution contains 707 distinct labeled observations and 180 test observations, each 2,048 pixels square. We counted 1,154 image–annotator records and 8,199 reference instances. There are 411 observations with one record, 145 with two and 151 with three. A date is the leading eight digits of the observation name. The main training and validation partitions span 525 and 131 dates with no date in common. The supplied training and test partitions share 31 dates. Unseen observation dates remain a separate generalization question.

|Study|Fit|Calibrate|Evaluate|Local estimate|
|---|---:|---:|---:|---|
|Detector series|561|74|72|Pool matched overlap and counts over 122 records|
|Hybrid series|532|82|93|Pool 153 records, 79 dates|
|Compact full-disk series|562|Validation reused|145|Average records within image, then average images|
|Structure study|447|115|145|Same 145-image evaluation, fixed E1 cutoff|

The image counts are physical observations. The local reports answer different questions and cannot support a common architecture ranking. Public and private columns in the tables below are the platform's displayed scores. All new tests are late submissions and have no effect on the competition ranking.

## From a disk to a list of objects

1. **Locate the disk.** The normalized baseline estimates the circle with coarse and fine Hough searches. It uses a 3 × 3 median filter and excludes the exterior before correcting intensity. A radial trend and a cubic spatial surface account for broad gradients. Percentile stretching, contrast-limited adaptive histogram equalization with a 4 × 4 grid and clip limit 1, and final normalization preserve the native grid.
2. **Generate a classical reference.** A signed Laplacian uses center weight −8 and eight neighbors at +1. Twenty intervals span the range from the median minus three standard deviations to the median. The upper boundary of the interval with greatest mean response determines the dark-pixel cutoff. Eight-connected regions pass through size, long-side and limb criteria. The original closing operation described in the dissertation was disabled in this implementation. See the [filter comparison](../../research_final/papers/filter_provenance_ja.md) for exact differences and the original pages.
3. **Estimate foreground probability.** The baseline uses widths 8, 16, 32 and 64, three pooling levels, bilinear upsampling, skip connections and a one-channel output. It has 122,321 parameters. With learning rate 0.001, positive weight 20 and four-step gradient accumulation, training selected the highest validation Dice at epoch 9 of 13. Tuning changed the loss and learning rate. Multiview training later treated raw, enhanced and normalized images as separate training examples, with the median removed from the network input path. Inference uses one normalized channel.
4. **Assemble instances.** A threshold and area limit turn a probability map into connected regions. A distance-based grouping rule can give fragments the same identity without filling the intervening pixels. At a 20-pixel radius, two expanded regions can meet across a gap of roughly twice that radius. A 22-feature histogram gradient boosting classifier uses shape, contrast, probability and context. Its five folds group dates. The upstream network was trained on the larger training pool, so this is only partial cross-fitting.
5. **Check each export.** A prediction row consists of an image and instance ID plus a compressed, column-major COCO mask. The checks reject overlaps within an image. A test image without retained objects has no prediction row. The inference manifest still covers all 180 images.

## Evaluation in a real crop

Let I denote the shared area of a predicted mask P and an annotated mask G. Intersection over union is I divided by |P| + |G| − I. Dice is 2I divided by |P| + |G|. For foreground evaluation, form a single union within each list of objects. At the instance level keep the objects separate. Assign pairs with IoU strictly greater than 0.5, maximizing the count and then overlap. Count the matches as TP, the unmatched predictions as FP and the unmatched references as FN.

|Quantity|Definition|
|---|---|
|Precision|TP / (TP + FP)|
|Recall|TP / (TP + FN)|
|Segmentation quality (SQ)|Mean IoU of the matched pairs|
|Recognition quality (RQ)|2TP / (2TP + FP + FN)|
|Panoptic quality (PQ)|2 × sum of matched IoUs / (2TP + FP + FN)|

Within a nonempty matched record PQ equals SQ × RQ. With no matches PQ is zero and the conditional mean overlap has no separate interpretation. Multiplying separately averaged SQ and RQ generally gives a different answer from averaging PQ. The competition example [7] can differ on overlapping input masks. We report the official scores directly.

In record 050103-20121007131134Ch a 267-pixel reference overlaps 264 pixels of a 571-pixel prediction. It misses only three foreground pixels, yet adds 307. The union has 574 pixels. IoU is 0.460 and Dice is 0.630. This pair fails the instance rule. Two other pairs pass, giving precision and recall of 2/3, SQ 0.7061, RQ 0.6667 and PQ 0.4708. The full foreground Dice of 0.8247 hides the missed identity. Slides 5–7 show these masks at matched coordinates.

## Experiments and results

### Training versus calibration

|System|Validation PQ|Public|Private|
|---|---:|---:|---:|
|Classical C|0.1247|0.10|0.10|
|U at 0.50, no area limit|0.1579|0.13|0.13|
|U at 0.70, minimum 350|0.2662|0.22|0.22|
|Low learning rate TL|0.1780|0.14|0.14|
|Medium learning rate TM|0.1449|0.12|0.12|
|Regularized TR|0.1652|0.14|0.14|
|Loss variant TP|0.1831|0.15|0.15|
|Same TP weights, cutoff 0.55, minimum 350|0.2771|0.23|0.23|

The four raw trials all used cutoff 0.50 with no area limit. The best raw variant used positive weight 5 and Dice weight 0.7. It gained 0.0252 over U. Calibrating U alone gained 0.1084 and removed 3,255 false detections while losing 32 matches. Comparing a calibrated model with an uncalibrated one would overstate the gain due to learning. All trials reused the development set.

At selected epochs 56, 71 and 81, the width-one initial head, width-one signed head and width-two signed head scored 0.1351, 0.2211 and 0.2521 locally. Their private scores were 0.11, 0.19 and 0.20. The later width-four network used staged widening and mean observer targets. The width-eight network began from the tuned checkpoint. Neither the width progression nor the final width comparison controls training history.

### Holding the candidates fixed

|Width|R reference|P tuned grouping|G all candidates|F selected|G to F private|
|---|---:|---:|---:|---:|---|
|4|0.2851|0.2996|0.2485|0.3437|0.20 → 0.28|
|8|0.2759|0.3064|0.2357|0.3403|0.20 → 0.27|

R uses minimum area 350 and respective cutoffs 0.60 and 0.55. P uses 0.40 and 350 or 0.30 and 600 with grouping radius 20. G and F share foreground threshold 0.30, area 20 and radius 20. F applies keep cutoffs 0.26 and 0.24. The checks show that every retained F mask comes unchanged from G on the validation and test sets. The G-to-F comparison isolates selection for those particular candidate sets. The R-to-F comparison measures the whole pipeline.

At width four, removing 1,652 false detections cost 89 matches. At width eight, removing 1,797 cost 57 matches. These are sums over the 249 validation annotations. A false detection refers to one annotator's reference. It is possible for a real feature to be absent from that reference. On the unlabeled test set, 1,137 of 2,295 and 1,119 of 2,341 candidates survived. Correctness cannot be assigned to individual test regions.


### Restoring a stopped experiment

We found trained outputs for E1–E3 and an unfinished E4. The run stopped during epoch four. The last complete checkpoint was from epoch three. We copied that state into an isolated folder, validated the original partition and provenance, and completed epochs four and five with the original training and calibration functions. Those epochs took 174.5 and 182.8 seconds on an RTX 3070 Ti Laptop GPU with 8 GB. AdamW used learning rate 0.001, weight decay 0.0001, seed 42 and four-step accumulation. An intermediate loss differed slightly from the interrupted trajectory. This is a newly completed continuation. The checkpoint and all original inputs were preserved.

The foreground decision used the E1 calibration result of 0.47, with a minimum of 350 pixels. E4 supervised all four undirected edge directions on the eight-neighbor grid. The graph decoder retained links of probability at least 0.5 between foreground pixels. E4CC used ordinary connectivity with identical E4 weights. E5 joined supported endpoints up to 12 pixels apart before area filtering. E6 used a 14-feature gradient boosting regressor fit on 70 calibration dates. A sweep on a separate 35 dates selected a cutoff of 0.15.

|Condition|Mean validation PQ|Public|Private|
|---|---:|---:|---:|
|E1 mask|0.0999|0.08|0.07|
|E2 add centerline loss, weight 0.3|0.1365|0.11|0.11|
|E3 add topology loss, weight 0.2|0.0892|0.07|0.07|
|E4CC add affinity loss, weight 0.2, ordinary connectivity|0.1557|0.13|0.13|
|E4 use learned links|0.1891|0.17|0.17|
|E5 join endpoints|0.1901|0.17|0.17|
|E6 select candidates|0.2502|0.22|0.22|

E4CC to E4 increased the match count by 51 and reduced false positives by 605. The graph can remove a weak bridge, but the measured effect also includes size filtering after the split. E5 changed the mean by only 0.00098. Twelve images improved and twelve worsened. E6 lost 106 matches while removing 1,932 false detections. Despite the gain, its displayed private score equaled calibrated U's 0.22. The structure study used fewer fit images and a fixed short schedule. It cannot establish an advantage over longer training.

### Historical submissions and recovered hybrids

The historical audit reconstructed 32 submitted files. Twenty-seven scored and five were rejected with overlapping predictions. Hash equality ties U-Net full-image v1 to 57290784. A visually similar tiled export contains a malformed run and remains unresolved. For the detector study, versions 7, 8, 9, 10 and 12 gave pooled PQ 0.3940, 0.3900, 0.4426, 0.4234 and 0.4201. Versions 7 and 8 assembled components of a union. Versions 9 and 10 used low and high hysteresis thresholds of 0.50 and 0.90, mean probability at least 0.75 and area at least 200. Version 12 lowered detector confidence to 0.10. Architecture, training and some preprocessing differed. The recovered version 9 export obtained 0.34 public and 0.32 private after the deadline.

An early hybrid failed with nonfinite loss and reported PQ 0.003451. The repaired training used FP32. H2 paired ResNet-34 and EfficientNetV2-S encoders. H3 increased the local pooled score from 0.4323 to 0.4443 and decreased the displayed private score from 0.35 to 0.34. The SAM and box-crop refiners reached calibration PQ 0.4367 and 0.4461 against H3's 0.4427. Neither crossed the required +0.01. Their exported H3 predictions were byte-identical. They supply no distinct test evidence for the refiners.

We additionally recovered a full-partition, five-epoch hybrid from notebook_runs and verified all its submitted masks using the stored candidates. For two subsequent local studies we ran the original trained models on 180 test images. A single dense model needs nine 1,024-pixel tiles at 256-pixel overlap, with four orientations each. The pair requires 72 tile evaluations per observation. Shared inference avoided computing the first member twice. To fit the laptop GPU we used one tile per batch instead of two for the ensemble. The original report verification used saved candidate sets and therefore does not bound the effect of this change on fresh inference.

|Hybrid pipeline|Report PQ|Public|Private|Submission|
|---|---:|---:|---:|---|
|Five-epoch hybrid|0.3406|0.29|0.28|59819279|
|Original H2|0.4323|0.36|0.35|58098330|
|One saved member|0.4245|0.36|0.35|59819349|
|Dense mean selected in tree search|0.4344|0.36|0.35|59819358|
|Revised H3|0.4443|0.36|0.34|58147464|

The short run and the two alternate recipes were submitted after the deadline. The three use exactly the same report image IDs as H2. None of the 30 late submissions exceeded the original private high of 0.35. Platform scores are rounded. The local values use full precision before display.

## Statistical interpretation and failure analysis

A paired percentile bootstrap of 131 observation dates kept images on the same day together. Each draw pooled all selected images with their multiplicities after taking the observer average. The following contrasts use 10,000 replicates and seed 20261214. They quantify variation across dates for these fixed models. Repeated use of validation, exploratory comparisons and weight initialization are additional sources of uncertainty.

|Change|Mean difference in PQ|Central 95% interval|Improved / tied / worse|
|---|---:|---|---|
|Ordinary to learned links|+0.03342|[0.02267, 0.04395]|109 / 7 / 29|
|Join endpoints|+0.00098|[−0.00004, 0.00225]|12 / 121 / 12|
|Select after reconnection|+0.06015|[0.04955, 0.07085]|121 / 9 / 15|
|Select fixed width-4 candidates|+0.09521|[0.08222, 0.10902]|128 / 8 / 9|
|Select fixed width-8 candidates|+0.10457|[0.09179, 0.11771]|131 / 9 / 5|

Three examples are especially informative. On observation 20140401014754Uh, two filaments shared one predicted ID and neither reached the overlap cutoff. Full-disk Dice rose from 0.7571 to 0.7880 while PQ fell from 0.5414 to 0.4746. On 20130828141354Bh, learned connections recovered the boundary between two filaments. On 20121218063534Lh, selection removed a match with IoU 0.772. Another crop near 94% of the disk radius loses the entire visible reference even as full-disk PQ improves. These cases were selected for legibility and measured differences. The frequency estimates use the complete validation set.

The original paired width comparison gave W4F minus W8F of 0.0034 with a 95% interval of [−0.0085, 0.0159]. The small width difference is unresolved. Removal of spurious candidates is the more reproducible finding. Its cost is an explicit loss of correct matches. Even the strongest historical systems have a gap between report and competition performance.

## Contributions and next study

This reconstruction adds three pieces of evidence to the project. It isolates selection on identical candidates, separates training with an affinity loss from using the learned graph, and links previously unsubmitted local outputs to independent official receipts. All are conditional findings for this archive. No physical test annotation was obtained. No model was trained on the competition test images.

For a confirmatory study, reserve unseen dates and observatories before tuning. Train the segmentation network within each fitting fold so that the selector sees out-of-fold masks. Repeat several initializations. Report detection and boundary changes jointly by area, contrast and radial position. Keep the endpoint and classifier controls separate. These steps would show whether the gains transfer without suppressing the thin structures most relevant to the catalog.

See the [research record](evidence_index.md) for the source and slide mapping, the [complete local evaluation](../../research_final/local_evaluation/README.md) for compatibility changes and exclusions, and the [Japanese manuscript](../../research_final/papers/filaments_ja.pdf) for the parallel report.

