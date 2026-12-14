# Revision record · 14 December 2026

All deliverables are new versions in research_final. The original notebooks, research notes, slides, scripts, evidence, staged files and Git histories remain in their original locations. The [document index](../research_data/document_index.csv) records the inspected working tree. Historical forms are identified in [Git changes](../research_data/git_changes.csv). The supplied Yuan dissertation remains an external source.

## How prior materials were revised

|Prior material in the workspace|Replacement and reason|
|---|---|
|research/filament_competition_2026-11-03/RESEARCH_REPORT.md and latest_run/RUN_ANALYSIS.md, YOLO_Solar_Filament_Optimization_Report.pptx|Paper §10 and supplement B use matched report IDs for the detector versions, distinguish unknown attributions and separate invalid submissions. The newer archive covers the subsequent hybrid and local work.|
|Best/repair_2026_11_04 and Best/analysis_2026_11_08, Best/analysis_2026_11_09|Reconstruct failed optimization, FP32 repair, scored H3 and the SAM and rectangular-crop decisions. The recovered box run completed both training legs. The prior was selected because the gain was below 0.01. Earlier partial local logs alone could not settle this.|
|Final/memo.md and Final/solar-filament-pre-processing-diagrams.md, Explanation/Notebook_Japanese_20261123 including merged decks|Sections 5–9, [supplement A](../papers/filter_provenance_ja.md), slides 11–16 and the figure atlas show the implemented transformations and the difference between classical and neural input branches. Historical tuning, width and structure outputs extend the earlier analysis.|
|panoptic_quality_explanation.pptx, panoptic_quality_solar_filaments.pptx and panoptic_quality_vibrant_guide.pptx|Slides 4–7 replace abstract examples with one multi-observer image and quantitative pixel/instance overlays. The paper and technical supplement distinguish local one-to-one assignment and the public evaluator's all-pairs approach.|
|research_presentation/research_summary.md, its bibliography, earlier presentations, speaker notes and media|A new eight-page paper with editable sources, a separate two-language supporting record, a 32-slide Japanese presentation with notes, independently timed audio, a narrated deck and an MP4. These files supersede the earlier research synthesis. The presentation uses current validation masks, individual examples and post-deadline receipts.|
|論文/Development of advanced algorithms to detect characterize and fo.pdf|The author identified this as a filter reference. Checked chapter 2 against the current settings, added [8] to the manuscript and bibliography, explained the adaptation in supplement A and added the filter demonstration, citations and spoken credit. The supplied third-party text was preserved.|

## Evidence corrections and editorial decisions

- Treated notebook code, executed sessions, submissions and analytical contrasts as different record types. Retained all 32 original submissions in the audit. The same file appears under multiple IDs, including three H3-related submissions. No leaderboard value was attached to Y9.
- Recomputed C, U and M from masks and polygon ground truth. Added observation-day intervals and examples where Dice and PQ diverge. Removed any interpretation of 142.68 seconds as the cost of 707 fresh predictions. The run included 416 cache hits.
- Added a four-row late check using the user-authorized Kaggle CLI with the previously trained networks and fitted estimators. All four were scored. The resulting scores are stored separately from the original historical snapshot.
- Rechecked the background polynomial while mapping the filters to Yuan. The runtime configuration and reproduced inputs use degree 3. Corrected the draft's degree-2 description. Confirmed that the classical closing operation is disabled. The learned path's distance grouping has a different purpose.
- Selected paired qualitative examples for improvements and failures. The first draft had too little context around the long filament and insufficient contrast for two small features. The rebuilt crops retain context and use a labeled shared window on the two dim examples. Spatial registration is checked against native pixels.
- Corrected synthesis readings, including 重なり, 値 and 二千四十八画素. Reworded the small-object result to specify IoU and clarified the date split of the classifier. Pauses were measured and adjusted, then the altered tracks were reviewed again.
- Added an English technical supplement and reading guide for readers of the earlier English work. The Japanese manuscript and talk provide the primary narrative. Deliberately left proposed experiments, unverified outcomes and secondary source copies out of the primary comparisons. The [exclusion register](../research_data/excluded_experiments.md) gives the row-by-row rationale.


## Local experimental follow-up · 14 December 2026

The original publication files are retained in [the first edition](../versions/first_edition.zip). No input model or original notebook was edited. A second inventory covered the local code, all reachable source histories, ignored checkpoints and saved predictions. It also identified a five-epoch full-data hybrid under notebook_runs. The short schedule was initially interpreted as diagnostic. Its full partition, 93-image report and verified 180-image export justified inclusion as H5.

The new [evaluation ledger](../local_evaluation/results.csv) adds 26 completed late files. A corrected checksum match links full-image U-Net v1 to 57290784. Previously unsubmitted YOLO26s v9 now has its own late receipt. The single-member and dense-mean replays both tied the previous high of 0.35 privately. They used different submitted masks. Replaying them does not establish equivalence beyond the platform's displayed precision.

The original E4 interruption remains documented. Copied state enabled two additional epochs and evaluation through E6. The revised paper separates the effect of graph decoding and the effect of pruning a fixed list. It adds three registered image examples, the cost of lost matches, and a bootstrap interval for each post-processing step. The Japanese edition now has ten pages, 42 slides and synchronized audio, captions and video. The additional English defense has 35 editable slides, a narrated version and an evidence index in research_presentation/revision_20261214.

