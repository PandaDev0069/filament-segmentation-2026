# Development of the filament experiments

[Experiment registry](experiment_registry.csv) · [Numerical results](experiment_results.csv) · [Source versions](version_evidence.csv) · [Exclusions](excluded_experiments.md)

The date field has different evidence behind it across stages. Use date_basis, source version, submission ID and original timestamps for chronology. The order field sorts the archive for reading. It cannot recover the exact launch order of concurrent jobs or undated drafts. Same-day ties use version, dependency and stable ID order. A dependency can indicate an experimental comparator or idea. It implies weight transfer only where the training record identifies a checkpoint.

## From baseline submissions to structural experiments

|2026|Evidence and observed result|Decision or implication|
|---|---|---|
|Sep 30 – Oct 7|EARLY, DETECT, NATIVE, POLY. The U-Net and detector baselines had public scores 0.23 and 0.14. Native-resolution detector processing reached 0.36. An exclusive polygon submission scored 0.35.|The submission format required separate masks. Resolution, training and mask construction changed together.|
|Oct 12–19|TILES used a harmonic proxy. FULL v1 later reported component PQ 0.3135 at threshold 0.60. Root 1f72e18 added full-image tests and the separate custom-Unet history began.|An object-level validation trace was needed to interpret improvements. The tile proxy has a different denominator.|
|Oct 28–30|custom-Unet 38f4ebb recorded CPU evaluation work. CUSTOM v7 has a recovered post-processing search, 50 epochs and pooled PQ 0.3531 on 141 records. The submitted file scored 0.28 / 0.27.|The search reused that validation sample. The engineering benchmark contributes timing evidence only.|
|Nov 2|Root 273af16 and 514b917 cover validation and detection work. YS reached 0.4166 locally and LEARN 0.2974 under its own settings. Raw Y1/Y4 reported 0.4129. Five submissions failed.|All five had intersecting instance masks. This separates an eligible competition output from a successful local run.|
|Nov 2–11|The solar-filament-0-33 branch retained a 72-image report group across Y7, Y8, Y9, Y10 and Y12. Union and connected components gave way to hysteresis. Y9 reached 0.4426 without a matching submission. Y10 and Y12 reached 0.4234 and 0.4201 with different private scores.|Use matched records within this branch. Treat changes in detector, channels, thresholds and training duration as a package.|
|Nov 4–7|NAN encountered nonfinite loss and report PQ 0.003451. The FP32 repair H2 reached 0.4323 on 93 images. A candidate-quality stage followed dense segmentation.|The earlier run is evidence of training instability. H2 becomes the comparator for subsequent work.|
|Nov 8–9|REPLAY and TREE on reused maps gave 0.4245 and 0.4344. FAIL1 and FAIL2 emitted partial scores before failure. H3 v3 completed, scoring 0.4443 locally. The private score fell from 0.35 to 0.34.|Repeated use of the same report group and differences in final evaluation constrain interpretation. Only the completed version has an attributed final file.|
|Nov 9|SAM and BOX tried resegmenting a crop. The best calibration results were 0.4367 and 0.4461 versus 0.4427 for the prior. Root 682de0c contains related tests.|The adoption margin was 0.01. Both methods retained the prior, leaving three byte-identical submissions. A new leaderboard result for either refiner cannot be inferred.|
|Nov 9–26|Root 7b35b73 added a filter exploration application. The Filters repository introduced median, bilateral and CLAHE implementations at 2a9167e, 58ad6dd and 7e94bfe and a modular pipeline at eda159f. P00–P11 document a six-image preview on Nov 23.|The classical baseline draws on Yuan (2011), chapter 2. P06 reached pooled Dice 0.5396. Four placements of bilateral smoothing remained below it. P11 is the retained configuration summary.|
|Nov 26–28|C and U use the full validation split. U improved both averages, with 37 contrary image-level changes. UC changed just the output settings. Four additional learning configurations and TC explored losses and thresholds. M used multiple training representations from the tuned weights.|Many small components had no match. Calibrating the original weights improved PQ more than changing the weights at the old threshold. M is the W8R comparator.|
|Nov 30 – Dec 7|E1–E3 separate mask, centerline and topology objectives. Five epochs gave 0.0999, 0.1365 and 0.0892. E4 stopped in epoch 4 in the recovered log. E5 and E6 have implementation evidence without a comparable full result.|Extra topology supervision did not improve this short protocol. Neither longer-run behavior nor an affinity result is established.|
|Dec 8–9|The narrow model widened from 1 to 2 to 4 features. Its continued training reached epoch 100 and selected epoch 96. Each width has a reference R, geometric processing P and learned-selection package F.|Both F configurations improved average PQ. Width 4 lost some correct matches. Width 8 gained some. The next controlled test would hold the candidate pool fixed.|
|Dec 14 JST|Four frozen CLI submissions after the deadline. W4R → W4F gave 0.25 → 0.28 private. W8R → W8F gave 0.24 → 0.27.|These four checks extend the evidence beyond development data. The historical submission plot and deadline ranking are unchanged.|

## Scope of the history

The parent repository has 27 HEAD ancestors and 49 other reachable revisions, including agent checkpoints. Filters has 6 revisions, custom-Unet 7, and UNet-PyTorch 41. The last repository supplies an inherited implementation and a different task's history. Its upstream examples are not solar experiments. The 130 commit records, 2,190 changed-path entries and 98 parseable historical notebook blobs are searchable in [commits](commits.csv), [changes](git_changes.csv) and [notebook revisions](notebook_revisions.csv).

The local HEADs were master b8f0fd9, Filters master eda159f, custom-Unet master afc3b9a and UNet-PyTorch main ae62970. Remote heads matched except the parent origin/master at a6816cb. No additional remote branches or tags were advertised at inspection. The root contains later uncommitted work. Source fingerprints identify those files independently of HEAD. A matching notebook code hash establishes code equivalence under the normalization in inventory.py. It does not establish identical runtime, inputs or weights.

## Additional evaluations on 14 December 2026

Each row represents a new late file. Local scores reuse the development data indicated. All official scores come from the CLI, outside the competition ranking.

|Run|Method|Local PQ|Public|Private|Receipt|
|---|---|---:|---:|---:|---|
|Y9|Recovered YOLO26s v9|0.4426|0.34|0.32|59817890|
|C|Classical candidates|0.1247|0.10|0.10|59817933|
|E1|mask|0.0999|0.08|0.07|59818077|
|E2|spine|0.1365|0.11|0.11|59818117|
|E3|connectivity|0.0892|0.07|0.07|59818120|
|E4CC|affinity CC control|0.1557|0.13|0.13|59818174|
|E4|affinity|0.1891|0.17|0.17|59818181|
|E5|reconnection|0.1901|0.17|0.17|59818184|
|U|Original U-Net|0.1579|0.13|0.13|59818225|
|UC|U-Net calibrated|0.2662|0.22|0.22|59818235|
|TP|Precision loss raw|0.1831|0.15|0.15|59818288|
|TC|Precision loss calibrated|0.2771|0.23|0.23|59818291|
|TL|Low LR|0.1780|0.14|0.14|59818302|
|TM|Medium LR|0.1449|0.12|0.12|59818344|
|TR|Regularized|0.1652|0.14|0.14|59818350|
|A1|Width 1 stage 1|0.1351|0.12|0.11|59818445|
|A2|Width 1 signed head|0.2211|0.19|0.19|59818452|
|A3|Width 2 signed head|0.2521|0.21|0.20|59818458|
|W4P|Width 4 tuned postprocessing|0.2996|0.26|0.25|59818586|
|W4G|Width 4 fixed candidates without selector|0.2485|0.21|0.20|59818596|
|W8P|Width 8 tuned postprocessing|0.3064|0.27|0.26|59818606|
|W8G|Width 8 fixed candidates without selector|0.2357|0.21|0.20|59818619|
|E6|scorer|0.2502|0.22|0.22|59818658|
|H5|Full five epoch hybrid FP32|0.3406|0.29|0.28|59819279|
|REPLAY|H2 member 1 selected recipe|0.4245|0.36|0.35|59819349|
|TREE|H2 ensemble selected recipe|0.4344|0.36|0.35|59819358|
