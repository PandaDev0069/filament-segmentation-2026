# Verification of the revised publications

14 December 2026. The Japanese manuscript, both language editions of the defense and the evaluation records use the same local and official results. The [limitations](limitations.md) distinguish technical verification from independent replication.

## Evidence and models

|Check|Result|
|---|---|
|History and local work|Four repositories, 130 reachable commit records, 2,190 changed paths and 98 parseable historical notebook blobs in the historical review. The expanded [source search](../local_evaluation/source_history.csv) includes Python and notebook objects. All 994 inventoried files and all 143 original checkpoint-like objects retained their recorded hashes.|
|Platform recovery|83 account entries screened, 34 associated with the project. 81 numbered versions, seven unversioned sources and the organizer evaluator v6 indexed. The archive retains [retrieval limitations](../kaggle_artifacts/missing_artifacts.md).|
|Input and split|707 labeled and 180 test JPEGs, each 2,048 pixels square. The 1,154 annotation records contain 8,199 instances. Validation has 145 physical images and 249 annotation records. Its 131 dates are absent from the 525 local training dates.|
|Registry|303 unique IDs and 101 result rows. The historical 277 entries include the first four late files. LATE2 adds 26 completed evaluations. [94 score checks](evidence_checks.txt) cover the historical and original verification layers. [The additional integrator](qa/integrate.log) verifies the new results independently.|
|Independent metrics|747 [earlier checks](../research_data/mask_recalculation.csv) and 1,743 [structure records](../local_evaluation/structure_recalculation.csv) checked against original masks. Integer counts agree. Score tolerance 10⁻¹². The original 996 width-condition validation records were replayed. The new fixed-candidate audit verified 145 subset relationships per width and rescored 249 records per selected width.|
|Report and controls|Detector checks used 122 matched views. Five hybrid reports pair the same 93 images across 79 dates. The short hybrid also reproduced every submitted test mask from saved candidates. See [paired hybrid results](../local_evaluation/hybrid_intervals.csv) and [the validation contrasts](../local_evaluation/paired.csv).|
|Submissions|32 original files with 27 scored and five overlapping rejections. The first four late files and all 26 additional files have official completed scores. All 30 late files cover 180 inputs with disjoint predictions. The [1,891 pairwise comparisons](../local_evaluation/mask_equivalence.csv) of the 62 exports check canonical mask content after stripping instance numbers. No late file duplicates an earlier complete prediction set.|
|Code tests|The [archived project test run](tests.txt) passed 54 tests with 78 warnings. The publication scripts additionally check their input data, exported files and cross-document consistency.|

## Documents and images

Word exported ten pages with seven figures and four tables. All pages contain text. The [page renders](qa/paper/) were inspected, including the new three-row example and paired intervals. Both language editions were rendered with desktop PowerPoint at 1,600 × 900. All 42 Japanese slides and 35 English slides passed native text-bound checks. Slides were reviewed using full renders, comparison sheets and close-up review of changed figures and text. No slide was flagged for overflow. The visual review used a monitor, without a physical lecture-room projector.

The Japanese deck contains 136 embedded picture placements and the English deck 114. The [image manifest](../research_data/roi_panels.json) records source hashes, image IDs, observer IDs, native crop origins, dimensions and panel hashes. Checks compare raw disks with the original grayscale files, check square boundaries, aspect ratios and embedded panel pixels, and reconstruct the crop location from each editable frame. A crop indicator must agree within 0.08 native pixel. The same display window is used for both dim examples. See [visualization conventions](../figures/README.md).

[Japanese slides 1–6](qa/slides1.jpg) · [7–12](qa/slides2.jpg) · [13–18](qa/slides3.jpg) · [19–24](qa/slides4.jpg) · [25–30](qa/slides5.jpg) · [31–36](qa/slides6.jpg) · [37–42](qa/slides7.jpg)

## Narration and playback

- [Japanese slide audit](qa/slide_audit.csv) and [media log](qa/media_final.log) confirm 42 scripts, 42 embedded WAV files, 288 sentences and 345 measured comma pauses. The 8,079 characters span 31 minutes 13.5 seconds including transitions. Rates range from 216.5 to 268 characters per minute. The voice is VOICEVOX:玄野武宏, style 11.
- The English deck has 35 scripts and WAV files, 2,895 words and a duration of 20 minutes 13.1 seconds including transitions. Rates range from 127.9 to 158.4 words per minute. The voice is Piper Lessac medium. Its checks are recorded under research_presentation/revision_20261214/qa.
- Every narrated slide has a matching script in its speaker notes, a single embedded audio track with the original bytes, zero-delay automatic start and an advance time just longer than its recording. The visual render is identical to the corresponding standard slide. Desktop PowerPoint also read each media duration.
- A local speech recognizer screened every recording. Mean normalized transcript similarity was 0.9402 in Japanese and 0.9578 in English. Names and numbers can be transcribed differently. Listening checks sampled both languages. The voices remain synthetic, with no independent human pronunciation certification or live playback test on another device.
- The [Japanese video audit](qa/video_final.log) decoded all 18,735 video frames. Maximum mean absolute RGB deviation on the reduced comparison grid was 2.4922 levels. Minimum per-slide audio correlation was 0.99953. All 288 captions matched the recorded sentences. The [chapter list](../narration/chapters.csv) ends at 00:31:13.500.

## File integrity

The [SHA-256 index](../SHA256SUMS.txt) covers all files in research_final except the index itself and Python bytecode caches. The English revision has a separate index. The [offline verifier](../scripts/verify_package.py) checks hashes, local links, Office archives, registry keys, result columns and both sets of late receipts. [Cross-publication checks](../scripts/final_review.py) verify the original input digests, report PQ arithmetic, lack of duplicate late predictions and placement of the three recovered hybrid results in each deck.
