# 太陽フィラメントの個体分割における候補選別の効果

Git から取得した場合は `python research_final/scripts/verify_package.py --git-snapshot` で検証できる。初版のバックアップ `versions/first_edition.zip` と再学習後の重み `local_evaluation/structure/models/E4_affinity/last.pt` はローカル保存のみで、両方のハッシュを記録した。引数を付けない検証ではこの2ファイルも必要となる。

MAGFiLO 1.0 コンペティション版　｜　2026年12月14日改訂　｜　[研究概要](reports/research_summary_ja.md)　[検証結果](reports/quality_assurance_report.md)

**検証画像145枚のうち37枚で、画素の重なりを表す Dice が上がっても、個体分割を評価する PQ は下がった。** 古典的処理と基準 U-Net を比較した結果である。一本を分けてしまう場合と、二本をまとめてしまう場合を、同じ範囲の参照マスクと予測で比較できる。

**追加検証**　手元で開発した実験など26件を追加提出し、全件の採点を確認した。単一モデルと確率平均はともに公開 0.36、非公開 0.35 で、従来の最高点に並んだ。先行する4件と合わせて締切後の検証は30件である。候補を固定した選別により、幅4と幅8の非公開スコアは 0.20 から 0.28、0.27 に上昇したが、検証時に正しく対応した個体も減った。

[追加26件の結果](local_evaluation/results.csv)　[提出記録](local_evaluation/scores.csv)　[追加実験の方法と制約](local_evaluation/README.md)　[初版の保存資料](versions/first_edition.zip)

## 発表と論文

|用途|資料|
|---|---|
|音声付きで視聴する|[ナレーション付き PowerPoint](presentations/research_presentation_narrated_ja.pptx) ・ [動画 MP4](presentations/research_presentation_ja.mp4) ・ [日本語字幕 VTT](presentations/research_presentation_ja.vtt)|
|自分で発表する|[編集用 PowerPoint](presentations/research_presentation_ja.pptx) ・ [投影用 PDF](presentations/research_presentation_ja.pdf) ・ [発表原稿](narration/narration_script_ja.md)|
|論文を読む・編集する|[論文 PDF 全10ページ](papers/filaments_ja.pdf) ・ [Word](papers/filaments_ja.docx) ・ [原稿 Markdown](papers/filaments_ja.md)|
|手法と出典を確認する|[補足資料 A　フィルター処理](papers/filter_provenance_ja.md) ・ [Supplement B · Methods and results](papers/technical_supplement.md) ・ [文献 BibTeX](references/references.bib)|
|図を再利用する|[図の一覧と表示条件](figures/README.md) ・ [原寸画像と拡大図](figures/atlas/) ・ [画像名と切り出し座標](research_data/roi_panels.csv)|

両方の PowerPoint に同じ原稿をノートとして収録した。全42枚、音声付きの所要時間は31分13.5秒。音声合成は **VOICEVOX:玄野武宏** を使用した。デスクトップ版 PowerPoint で「スライド ショー」を先頭から開始し、タイミングとナレーションを有効にすると自動再生される。動画の字幕は同名の VTT をプレーヤーに読み込む。

[各スライドの音声](narration/audio/)　[読み方](narration/pronunciation_dictionary.md)　[再生時間](narration/slide_timings.csv)　[全章の開始位置](narration/chapters.csv)

|開始時刻|スライド|見どころ|
|---|---|---|
|01:31|3～7|太陽全面から暗い筋を探し、注釈の違い、IoU、Dice、適合率、再現率、SQ、RQ、PQ を実画像で確かめる。|
|07:51|11～16|円盤検出から輝度補正、古典候補、三段 U-Net と個体の抽出までを追う。|
|12:51|18～20|小さな筋の検出と見落とし、細長い一本の分断を比べる。|
|15:36|22～26|分断が解消した例、誤検出が消えた例、過剰な統合、太陽の縁での見落としを比べる。|
|20:40|29～30|追加提出4件の採点結果と、正解が公開されていない画像での予測の違いを確認する。|
|22:07|31～36|中断した学習を再開し、二本の筋を分けた箇所と、正しい候補が消えた箇所を追う。|
|26:30|37～42|候補を固定した比較、複合モデルの公式評価と観測日による変動を確認する。|

![2本のフィラメントを1個体とした誤り。各予測欄で同色が同一個体を示す。](reports/qa/slides/25.png)

## Research record

The method draws on Chapter 2 of [Yuan Yuan’s 2011 NJIT dissertation](https://digitalcommons.njit.edu/dissertations/269/). [Supplement A](papers/filter_provenance_ja.md) maps the original pages to the implemented solar disk detection, radial correction, cubic background fit and signed Laplacian threshold. It identifies project-specific decisions, including the disabled closing step. On the illustrated observation the reconstructed input and candidate mask matched the stored pixels exactly.

### First four late submissions

The Kaggle CLI returned the scores below for 180 test images per condition. The neural weights stayed fixed within each pair. These four submissions reused the original weights. R denotes the reference settings and F includes learned candidate selection. Local PQ gives each of the 145 validation images equal weight. The last two columns are the official late scores at the precision returned by Kaggle. These submissions do not affect the original competition standings.

|Condition|Submission ID|Predicted instances|Local PQ|Public|Private|
|---|---:|---:|---:|---:|---:|
|W4R|59815265|1,652|0.2851|0.25|0.25|
|W4F|59815212|1,137|0.3437|0.29|0.28|
|W8R|59815689|1,632|0.2759|0.24|0.24|
|W8F|59815268|1,119|0.3403|0.29|0.27|

Private scores rose by 0.03 at both widths. Threshold, minimum area, grouping and classifier settings changed together. These comparisons measure their combined effect. The difference in validation PQ between W4F and W8F was 0.0034, with a paired 95% interval of −0.0085 to 0.0159 across observation days. Training conditions also differed. The evidence does not establish a superior width.

[CLI receipts](kaggle_artifacts/late/scores.csv) · [File hashes and settings](research_data/late_verification.csv) · [Paired estimates](research_data/paired_by_date.csv) · [Original 32 submissions](research_data/submission_audit.csv)

### Follow-up on local experiments

The [second series](local_evaluation/results.csv) includes two new controls that isolate selection. W4G and W8G both scored 0.20 privately. Switching on the classifier for the same candidates increased these scores to 0.28 and 0.27. It removed 1,652 and 1,797 false detections at a cost of 89 and 57 matches in validation. The completed E4–E6 study reached 0.22 privately. The [hybrid report](local_evaluation/hybrid_intervals.csv) compares pooled scores on the same 93 images. The single member and the two-model mean tied H2 at 0.35 private with 36 and 72 dense tile evaluations per observation, respectively. No late submission exceeded the previous high at displayed precision.

The English presentation, spoken script and source index are in the sibling directory research_presentation/revision_20261214. The previous English edition remains in place.

### Trace a claim to its source

1. Start with the [timeline](research_data/experiment_timeline.md) and [authoritative registry](research_data/experiment_registry.csv). Its 303 rows include 66 analytical records, 30 late checks and supporting notebook and submission records. Use the stage and status fields to distinguish executions from source copies.
2. Match an ID to the [results](research_data/experiment_results.csv), [evidence index](research_data/evidence_index.md), [version history](research_data/version_evidence.csv) and [exclusion decisions](research_data/excluded_experiments.md). The [independent mask recalculation](research_data/mask_recalculation.csv) covers 747 annotation-level comparisons.
3. Consult the [download manifest](kaggle_artifacts/download_manifest.csv) and [recovery limits](kaggle_artifacts/missing_artifacts.md). The four Git repositories and 34 project notebook identifiers yielded a partial history. Seven notebook sources lacked a version number and [41 sessions](kaggle_artifacts/partial_sessions.csv) had incomplete file listings. Missing results remain unknown.
4. See the [revision record](reports/research_revision_log.md), [scientific limits](reports/limitations.md), [quality review](reports/quality_assurance_report.md) and [reproduction guide](reports/reproducibility_report.md) for scope, checks, software and commands. The original research files and remote notebooks were preserved.

The documents and media open independently. Recalculation also uses [existing workspace files](reports/external_inputs.csv), including source observations and local checkpoints. Historical collection scripts target the original snapshot. Use a separate working copy for fresh discovery or regeneration. The [SHA-256 index](SHA256SUMS.txt) covers the packaged files except itself and Python bytecode caches. Run `python research_final/scripts/verify_package.py` from the project root to verify the copy offline.

