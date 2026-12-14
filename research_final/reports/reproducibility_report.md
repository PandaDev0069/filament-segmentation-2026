# Reproduction guide

The project root is the directory containing Final, Best, MAGFilo_1.0_Kaggle_2026 and research_final. The material is an evidence archive and a set of analysis scripts. Keep those original folders and their relative paths for recomputation. The finished documents, slides, video, audio, charts and tables open independently. Use a working copy for regeneration because the scripts write files with the same names. No step below makes a submission.

## Environment

The investigation ran on Windows. The research environment was Python 3.12.10 with PyTorch 2.14.1+cu132, scikit-learn 1.9.1, OpenCV 5.0.0.93 and the official Kaggle packages. Frozen inference used a GeForce RTX 3070 Ti Laptop GPU with mixed precision. The document environment used Python 3.14.10, desktop Word and PowerPoint through pywin32, Meiryo and Yu fonts. See [research versions](python_12.txt) and [publishing versions](python_14.txt). ijson was added to the research environment for streaming. python-docx and PyMuPDF were added to the user Python environment for document creation and verification. No virtual environment or model download is bundled.

For a fresh audio build FILAMENT_MEDIA should point to a directory containing the existing voicevox-python package tree, voicevox-core with OpenJTalk dictionary, voicevox_onnxruntime.dll and models/vvms/4.vvm, transcribe with faster-whisper, whisper-models with the cached Systran small model and media/imageio_ffmpeg/binaries with the FFmpeg executable. The default is a preexisting temporary directory named filament-research-62820 in the local temporary folder. Original media binaries and model weights are external dependencies. The WAVs, presentation PNGs and VTT remain usable if that directory is removed.

## Scientific reconstruction

The following commands use PowerShell from the project root. The artifact snapshot is frozen. To check the existing results without rerunning experiments, use the last two audits below.

~~~powershell
$env:PYTHONUTF8 = '1'
$pythonResearch = '.\.venv\Scripts\python.exe'
& $pythonResearch research_final/scripts/rescore.py
& $pythonResearch research_final/scripts/stats.py
& $pythonResearch research_final/scripts/consolidate.py
& $pythonResearch research_final/scripts/integrate.py
& $pythonResearch research_final/scripts/late.py validate
& $pythonResearch research_final/scripts/late.py width8reference validate
& $pythonResearch research_final/scripts/evidence_audit.py
python research_final/scripts/media_audit.py
~~~

1. **Reference masks.** rescore.py verifies the input geometry, annotation digest, selected checkpoint hashes and dates. It streams COCO annotations, rasterizes polygons, preserves list identity and evaluates one image at a time. C comes from prepared candidates, U from the original normalized predictions, M from the later multiview run. See [dataset counts](../research_data/dataset.json) and [747 comparisons](../research_data/mask_recalculation.csv).
2. **Matching.** A reward greater than any possible change in total IoU is added to each edge above 0.5. A linear assignment maximizes this reward first and overlap second. Invalid edges are discarded. The foreground union and instance list are evaluated separately. The reference tables match to an absolute tolerance of 1e−12.
3. **Aggregation and precision.** stats.py checks the 249 records per post-processing condition, image-level aggregation and structure partitions. It uses a paired date bootstrap with 10,000 draws and seed 20261213. The saved contrast order matters to reproduce draws exactly. evidence_audit.py recomputes the hybrid ratio of sums on independently sampled date clusters with the same seed. See [paired estimates](../research_data/paired_by_date.csv) and [hybrid estimate](../research_data/hybrid_bootstrap.json).
4. **Lineage.** consolidate.py calls registry.py and lineage.py to materialize the original registry. Run integrate.py after consolidate.py to produce 303 rows. The first 277 rows are heterogeneous records. Use stage=analysis for the 66 analytical rows, and stage=late verification for 30 post-deadline checks including the 26 additional rows with prefix LATE2. Source rows provide provenance. They are not independent replications. Empty values mean unknown or inapplicable. Version code fingerprints join code cells in order, strip outer whitespace and normalize carriage returns. The SHA of the saved bytes is distinct from that fingerprint.
5. **Historical versus current inference.** late.py loads the trusted project estimators and validates the saved masks before inference. The validate option stops after evaluation. For full offline regeneration in a working copy, omit validate for the first three configurations and run again with width8reference for W8R. The script uses temporary prepared inputs, checks four validation images against stored preprocessing, asserts all 180 test images are present, then checks mask round trips, disjointness and identifier uniqueness. Exact byte equality of new inference is hardware and library dependent. See [late receipts](../research_data/late_verification.csv). The original output files, command receipts, status polling history and validation replays remain under kaggle_artifacts/late.
6. **Verification.** evidence_audit.py also checks file hashes, reads compressed logs, validates paired image identifiers and rechecks submissions. The media audit validates both decks after native rendering. [External inputs](external_inputs.csv) identifies important original files by SHA-256. Per-image hashes are in the local prepared and prediction metadata and the ROI index.

## Figures and publishing

~~~powershell
$pythonResearch = '.\.venv\Scripts\python.exe'
& $pythonResearch research_final/figures/build.py
& $pythonResearch research_final/figures/solar.py
& $pythonResearch research_final/figures/mine.py
& $pythonResearch research_final/figures/testcases.py
& $pythonResearch research_final/figures/atlas.py
python research_final/scripts/paper.py
python research_final/scripts/slides.py
python research_final/scripts/voice.py
python research_final/scripts/pace.py
& $pythonResearch research_final/scripts/check_audio.py
python research_final/scripts/powerpoint.py static narrated
python research_final/scripts/video.py
python research_final/scripts/media_audit.py
python research_final/scripts/contact.py reports/qa/slides 555 312 2 3
python research_final/scripts/contact.py reports/qa/paper 330 468 3 3
& $pythonResearch research_final/scripts/package_index.py
python research_final/scripts/package_index.py manifest
~~~

The final narration script supplies titles and notes. voice.py uses cached tracks only when the text and pronunciation match. To force resynthesis after a change in voice or rate, build with empty audio and ASR directories in a copy. pace.py edits silence and constant track gain. It preserves the synthesized waveform timing within speech. For already supplied WAVs, the media audit, slides builder and video encoder can use the existing timing sheet without voice synthesis. Video verification alone uses video.py check. Native Office controls typography and embedded media. Scripts calling COM should run in a desktop session.

## Collection provenance

The authenticated Kaggle CLI and SDK were used to list account and competition notebooks, query numeric versions, collect output listings and inspect submission history. The SDK calls are in recover.py, outputs.py, targeted.py and extra_evidence.py. inventory.py inventories local sources and reachable Git history. Recovery scripts are retained for audit. A fresh discovery in the historical folder would mix new submissions into the pre-deadline snapshot and should use a separate output tree. The CLI query used to read scores was kaggle competitions submissions filament-segmentation-2026 --csv. The four authorized CSV uploads used the Kaggle competition submission command. No automatic resubmission is in the build. The first CLI wait timed out after upload. Subsequent listing showed it was accepted, so it was never retried.

The [manifest](../kaggle_artifacts/download_manifest.csv) describes retrieval attempts and local reuse. [Recovery boundaries](../kaggle_artifacts/missing_artifacts.md) lists partial and missing artifacts. The read-only historical analysis never edits remote kernels. Credentials, signed URLs and authentication files are unnecessary for replaying the local results.


## Local follow-up and publication build

The [replay protocol](../local_evaluation/README.md) lists the prerequisites and sequence for all 26 additional files. The original 277 entries stay in the registry, with one attribution correction for FULL and historical status annotations for the new follow-ups. The [publication builder](../scripts/publish_local.ps1) operates on the collected evidence and does not submit predictions. Run it from the project root after generating both sets of charts. This build uses Python 3.12 for the analysis and Piper, and Python 3.14 for Office automation, VOICEVOX and the video wrapper. The local model and executable cache is set with FILAMENT_MEDIA. PowerPoint and Word are required for native renders. Keep an isolated copy because the reconstruction overwrites generated publications. No user source notebook is overwritten.

After consolidating the original registry, run integrate.py before evidence_audit.py. For additional controls run check_structure_masks.py, local_stats.py, hybrid_intervals.py and compare_exports.py. For figure builds run figures/local_cases.py publish after rebuilding the original atlas, followed by figures/english_charts.py and figures/local_plots.py. Regenerate manifests only after all outputs and reports are stable.
