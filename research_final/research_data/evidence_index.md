# Evidence by analytical claim

Paths start at the workspace root. The registry links sources, split, hyperparameters, metrics, execution state and exclusions. Secondary sources are listed in version_evidence.csv and git_changes.csv. Missing values mean unknown or inapplicable. They are never numerical zero by default.

|ID|Role|Evidence|Secondary evidence|
|---|---|---|---|
|EARLY|Establish submission floor|research_final/kaggle_artifacts/submissions.csv|research_final/kaggle_artifacts/submissions/56714865.csv|
|DETECT|Compare proposal route|research_final/kaggle_artifacts/submissions.csv|research_final/kaggle_artifacts/submissions/56749007.csv|
|NATIVE|Native detail|research_final/kaggle_artifacts/submissions.csv|research_final/kaggle_artifacts/submissions/56801797.csv|
|POLY|Avoid mask overlap|research_final/kaggle_artifacts/submissions.csv|research_final/kaggle_artifacts/submissions/56908175.csv|
|TILES|Densely segment dark filaments|research_final/kaggle_artifacts/outputs/solar-filament-u-net/v9/log.json.gz||
|FULL|Avoid tile seams|research_final/kaggle_artifacts/outputs/solar-filament-u-net-full-res/v1/threshold_validation.csv||
|CUSTOM|Instance-sensitive training|research_final/kaggle_artifacts/outputs/solar-filament-unet-pq/v7/results_summary.json||
|LEARN|Refine masks|research_final/kaggle_artifacts/outputs/solar-filament-learn/v1/selected_settings.json||
|YS|Refine masks|research_final/kaggle_artifacts/outputs/solar-filament-yolo-sam/v1/validation_summary.json||
|Y1|Check raw instances|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v4/report_metrics.csv||
|OVERLAP|Validate disjointness|research_final/research_data/submission_audit.csv||
|Y7|Recover masks from probability maps|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v7/report_per_annotator.csv|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v7/submission_audit.json|
|Y8|Recover masks from probability maps|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v8/report_per_annotator.csv|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v8/submission_audit.json|
|Y9|Recover masks from probability maps|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v9/report_per_annotator.csv|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v9/submission_audit.json|
|Y10|Recover masks from probability maps|research/filament_competition_2026-11-03/latest_run/report_per_annotator.csv|research/filament_competition_2026-11-03/latest_run/submission_audit.json|
|NAN|Stabilize training|Best/repair_2026_11_04/REPAIR_REPORT.md|research_final/kaggle_artifacts/outputs/solar-filament-notebook/v1/report_metrics.json|
|H2|Local and competition transfer|Best/analysis_2026_11_09/v3_paired_report_comparison.json|Best/analysis_2026_11_08/latest_run_evidence.json|
|H3|Local and competition transfer|Best/analysis_2026_11_09/v3_paired_report_comparison.json|Best/analysis_2026_11_09/pilot_full_run_evidence.json|
|SAM|Refine candidates|Best/analysis_2026_11_09/sam_full_output/filament_sam_refiner_v4_e0126ca5fa/selected_refinement.json||
|BOX|Refine instances|research_final/kaggle_artifacts/outputs/filament-box-crop-v5/v1/selected_refinement.json|research_final/kaggle_artifacts/outputs/filament-box-crop-v5/v1/refiner_report.json|
|Y12|Recover masks from probability maps|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v12/report_per_annotator.csv|research_final/kaggle_artifacts/outputs/solar-filament-0-33/v12/submission_audit.json|
|P00|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|P05|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|P06|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|P07|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|P08|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|P09|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|P10|Develop candidate pipeline|Final/processed_images/solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv||
|C|Recover foreground|Final/processed_images/normalized_unet_full/tables/metrics_per_annotator.csv|research_final/research_data/mask_recalculation.csv|
|U|Recover foreground|Final/processed_images/normalized_unet_full/tables/metrics_per_annotator.csv|research_final/research_data/mask_recalculation.csv|
|T_low_lr|Separate weight changes|Final/processed_images/normalized_unet_tuned_full/raw_leaderboard.csv||
|T_medium_lr|Separate weight changes|Final/processed_images/normalized_unet_tuned_full/raw_leaderboard.csv||
|T_regularized|Separate weight changes|Final/processed_images/normalized_unet_tuned_full/raw_leaderboard.csv||
|T_precision_loss|Separate weight changes|Final/processed_images/normalized_unet_tuned_full/raw_leaderboard.csv||
|UC|Separate threshold changes|Final/processed_images/normalized_unet_tuned_full/comparison.csv||
|TC|Separate threshold changes|Final/processed_images/normalized_unet_tuned_full/comparison.csv||
|M|Recover foreground|Final/processed_images/normalized_unet_multiview_full/tables/metrics_per_annotator.csv|research_final/research_data/mask_recalculation.csv|
|E1|Test structural supervision|Final/processed_images/structure_controlled_full/tables/E1_mask_per_image.csv||
|E2|Test structural supervision|Final/processed_images/structure_controlled_full/tables/E2_spine_per_image.csv||
|E3|Test structural supervision|Final/processed_images/structure_controlled_full/tables/E3_connectivity_per_image.csv||
|W4R|Control false positives|Final/processed_images/normalized_unet_width_ablation/postprocess_filter/validation_per_annotator.csv|Final/solar-filament-unet-postprocess-filter.ipynb|
|W8R|Control false positives|Final/processed_images/normalized_unet_width_ablation/postprocess_filter/validation_per_annotator.csv|Final/solar-filament-unet-postprocess-filter.ipynb|
|W4P|Control false positives|Final/processed_images/normalized_unet_width_ablation/postprocess_filter/validation_per_annotator.csv|Final/solar-filament-unet-postprocess-filter.ipynb|
|W4F|Control false positives|Final/processed_images/normalized_unet_width_ablation/postprocess_filter/validation_per_annotator.csv|Final/solar-filament-unet-postprocess-filter.ipynb|
|W8P|Control false positives|Final/processed_images/normalized_unet_width_ablation/postprocess_filter/validation_per_annotator.csv|Final/solar-filament-unet-postprocess-filter.ipynb|
|W8F|Control false positives|Final/processed_images/normalized_unet_width_ablation/postprocess_filter/validation_per_annotator.csv|Final/solar-filament-unet-postprocess-filter.ipynb|
|LATE_W4F|Test frozen pipeline after deadline|research_final/kaggle_artifacts/late/W4F.csv|research_final/kaggle_artifacts/late/scores.csv|
|LATE_W4R|Test frozen pipeline after deadline|research_final/kaggle_artifacts/late/W4R.csv|research_final/kaggle_artifacts/late/scores.csv|
|LATE_W8F|Test frozen pipeline after deadline|research_final/kaggle_artifacts/late/W8F.csv|research_final/kaggle_artifacts/late/scores.csv|
|LATE_W8R|Test frozen pipeline after deadline|research_final/kaggle_artifacts/late/W8R.csv|research_final/kaggle_artifacts/late/scores.csv|

## Additional evaluations on 14 December 2026

The rows with prefix LATE2 record new evaluations. The original entries retain historical status. Source paths below start at research_final/local_evaluation. Official scores are recorded in scores.csv and checks.jsonl.

|Run|Validation or report evidence|Prediction and settings|Reference|
|---|---|---|---|
|LATE2_Y9|report_per_annotator.csv in solar-filament-0-33/v9|submissions/Y9.csv and Y9.json|59817890|
|LATE2_C|C_validation.csv|submissions/C.csv and C.json|59817933|
|LATE2_E1|E1_validation.csv|submissions/E1.csv and E1.json|59818077|
|LATE2_E2|E2_validation.csv|submissions/E2.csv and E2.json|59818117|
|LATE2_E3|E3_validation.csv|submissions/E3.csv and E3.json|59818120|
|LATE2_E4CC|E4CC_validation.csv|submissions/E4CC.csv and E4CC.json|59818174|
|LATE2_E4|E4_validation.csv|submissions/E4.csv and E4.json|59818181|
|LATE2_E5|E5_validation.csv|submissions/E5.csv and E5.json|59818184|
|LATE2_U|U_validation.csv|submissions/U.csv and U.json|59818225|
|LATE2_UC|UC_validation.csv|submissions/UC.csv and UC.json|59818235|
|LATE2_TP|TP_validation.csv|submissions/TP.csv and TP.json|59818288|
|LATE2_TC|TC_validation.csv|submissions/TC.csv and TC.json|59818291|
|LATE2_TL|TL_validation.csv|submissions/TL.csv and TL.json|59818302|
|LATE2_TM|TM_validation.csv|submissions/TM.csv and TM.json|59818344|
|LATE2_TR|TR_validation.csv|submissions/TR.csv and TR.json|59818350|
|LATE2_A1|A1_validation.csv|submissions/A1.csv and A1.json|59818445|
|LATE2_A2|A2_validation.csv|submissions/A2.csv and A2.json|59818452|
|LATE2_A3|A3_validation.csv|submissions/A3.csv and A3.json|59818458|
|LATE2_W4P|W4P_validation.csv|submissions/W4P.csv and W4P.json|59818586|
|LATE2_W4G|W4G_validation.csv|submissions/W4G.csv and W4G.json|59818596|
|LATE2_W8P|W8P_validation.csv|submissions/W8P.csv and W8P.json|59818606|
|LATE2_W8G|W8G_validation.csv|submissions/W8G.csv and W8G.json|59818619|
|LATE2_E6|E6_validation.csv|submissions/E6.csv and E6.json|59818658|
|LATE2_H5|H5_report.csv|submissions/H5.csv and H5.json|59819279|
|LATE2_REPLAY|REPLAY_report.csv|submissions/REPLAY.csv and REPLAY.json|59819349|
|LATE2_TREE|TREE_report.csv|submissions/TREE.csv and TREE.json|59819358|
