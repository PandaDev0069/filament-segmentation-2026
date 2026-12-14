# 図版の出典と表示規則

各図の PNG と PDF は同じ集計から出力した。スライドの説明・表・拡大枠は PowerPoint で編集できる。折れ線・散布図・図版は別ファイルで再作成できる。[実験台帳](../research_data/experiment_registry.csv) の ID を使って原記録を参照する。

|ファイル名|内容と単位|出典|
|---|---|---|
|[dataset](dataset.pdf)|観測年・注釈者数別の画像枚数|配布版の画像名と U の inventory.csv。707枚を重複なく数えた。|
|[pipeline](pipeline.pdf)|20110914063134Lh の観測画像、正規化入力、古典候補|原画像と C・U の prepared/images, prepared/candidates|
|[architecture](architecture.pdf)|三段 U-Net の解像度と特徴数|U、Final/normalized_unet_pipeline.py。px は一辺の画素数、ch は特徴数。|
|[history](history.pdf)|学習損失・検証損失と検証 Dice の13エポック|U の保存履歴。縦の破線は採用した第9エポック。|
|[cases](cases.pdf)|20220104043050Uh と 20200105073250Uh の310画素四方。参照は水色、予測は緑|C と U、注釈 040302 と 020101。[座標と全面 Dice](../research_data/case_windows.csv)|
|[discordance](discordance.pdf)|同じ145枚の Dice と PQ の差。三角は改善方向が異なるうち Dice が上がった37枚|[C・U の再計算結果](../research_data/mask_recalculation.csv)|
|[tuning](tuning.pdf)|重みの追加学習としきい値・面積を変えたときの平均 PQ|U、T_precision_loss、UC、TC|
|[widths](widths.pdf)|候補作成・選別の3条件と2種類の特徴幅|W4R/P/F、W8R/P/F。平均 PQ は画像均等。|
|[paired](paired.pdf)|検証画像の平均 PQ 差と95%区間|[観測日単位の対応差](../research_data/paired_by_date.csv)|
|[structure](structure.pdf)|5エポックでの平均 PQ と画素 Dice|E1～E3。共通しきい値0.47。|
|[submissions](submissions.pdf)|締切前の32提出。下端の×は採点されなかった記録|[復号監査](../research_data/submission_audit.csv)。×の縦位置は負の点数を意味しない。|
|[resources](resources.pdf)|左は記録された実行時間、右はパラメータ数|H2 の latest_run_evidence.json と BOX の session_timing.json にある H3 と BOX の秒数を時間に換算。実行内容が異なるため推論速度の比較には使えない。|
|[timeline](timeline.pdf)|初期提出から候補選別までの6時点|[日付と出典](../research_data/experiment_timeline.md)|
|[disk](disk.png)|表紙用の Hα 疑似カラー画像|20110914063134Lh。一辺2,048画素。半径99%以内の0.25～99.85パーセンタイルを伸張して単調な色階調を適用し、円盤外を透過した。定量計算には未使用。|

## 拡大図と注釈

[座標表](../research_data/roi_panels.csv) と [パネルごとのハッシュ](../research_data/roi_panels.json) はスライド番号に対応する。原点は配布 JPEG の左上。x は右、y は下を正とし、範囲は [x, x+side) × [y, y+side) とした。図の回転・反転はない。原画像から直接切り出し、各欄の縦横比を保った。7枚目は6枚目の3領域を再掲した。14枚目の入出力には16枚目と同じ範囲を使った。

![分断の例](../reports/qa/slides/22.png)

**表示方法**　全体像は元の8ビットグレースケールである。18・19枚目の拡大原画像だけは、共通の輝度範囲96～155を0～255に線形変換し、範囲外を表示上で飽和させた。重畳欄では背景の輝度を一律69%とし、マスクを92%の不透明度で重ねた。生の二値マスクの輪郭に沿って色を置き、境界の膨張や平滑化は行わなかった。確率は保存済み16ビットの値を65,535で割った。補正結果は表示時に0～255に収めた。13枚目の応答表示は −1～1 に固定した。

**色の定義**　水色は単独の参照、緑は単独の予測。画素を比較する欄では共通を緑、予測のみを朱、参照のみを青で示す。個体ごとの色分けでは同じ欄の水色と桃色は別個体であり、異なる欄の同色は対応を保証しない。30枚目は全欄が予測である。

|スライド|画像名・注釈者|選択基準・実験|
|---|---|---|
|3、11～13|20150825082034Lh・010402|曲がりと幅の違いがある長い筋。原画像から C・U の前処理を再現。|
|4～7、14、16、22|20121007131134Ch・050103 と 050101|注釈面積の差、対応2組と未対応1組、U の分断、W4R と W4F の統合を同一画像で確認。|
|18、19|20220104043050Uh・040302、20200105073250Uh・020101|検証145枚の全面 Dice の差が最大・最小の例。C と U で一辺110画素。|
|20|20120519070814Th・010401|細長い一本が U の二つの予測に重なり、個別には対応しない例。|
|24|20141004075414Th・010203|W4R と W4F の偽陽性数の減少が最大の注釈記録。3,175画素の偽陽性が消えた。|
|25|20140401014754Uh・030401|別々の参照を高い割合で覆う一つの W4F 予測を選んだ。W4R では二つに分かれていた。|
|26|20150621161314Mh・050202|外接矩形中心が太陽半径の約94%の位置。W4R で部分検出、W4F で見落とした。|
|30|20111017113714Th・テスト|H3 の外接矩形の長辺が120～280画素である候補について、Y12 と W4F に対する最大 IoU の差が大きい例。Y12 は solar-filament-0-33 v12、H3 は filament-v3-warm-start-pilot v3、W4F は提出59815212。|

ローカル実験には Kaggle の版番号がない。対応する Final 配下のノートブックとコード指紋の先頭12桁は、C・U・M が normalized-three-level-unet（e9a97c90aecf）、追加学習が normalized-three-level-unet-tuned（[全文指紋](../research_data/local_notebooks.csv)）、W4 の幅変更が unet-one-channel-ablation（c568c1084a7d）、候補選別が unet-postprocess-filter（cedcc9c9c237）、構造実験が structure-controlled-experiments（3c2afcae4e3e）である。作業中のコードと実行時の重み・出力の証拠は分けて管理した。

[候補探索](mine.py)、[テスト比較](testcases.py)、[表示生成](atlas.py)、[集計図](build.py)、[表紙と時系列](solar.py)を収録した。例の選択は誤りの仕組みを説明するためのものである。発生頻度は全体集計を用いて判断する。


## 追加検証の図

[構造実験の例](new_examples.png)は日本語版33～35枚目と同じ座標を使う。左上を原点とし、座標は x、y、一辺の順で示す。原画像はすべて 2,048 × 2,048 画素である。拡大図の背景には同じ観測画像の輝度の69%を使い、指定色を不透明度92%で重ねた。解析用のマスクは変更していない。

|スライド|観測画像と注釈番号|座標|比較|
|---|---|---|---|
|33|040301-20130828141354Bh|786, 1370, 265|E4CC と E4。水色と桃色は個体を区別する。|
|34|010203-20141004075414Th|1324, 714, 150|E4 と E5。細い筋に対する端点の再接続。|
|35|010402-20121218063534Lh|586, 516, 150|E5 と E6。正しい候補が除かれた例。|

34、35枚目では水色が参照で、重畳図では緑が一致、朱色が予測のみ、青が参照のみの部分である。前二例は注釈記録の PQ 上昇幅が大きい10件、最後は低下幅が大きい10件から、最長辺435画素以下で対応の有無が変化した個体を調べた。選択の手順と値を[生成プログラム](local_cases.py)と[候補の記録](../local_evaluation/object_screen.csv)に残した。学習コードは Final の構造実験ノートブック（3c2afcae4e3e）である。

[構造実験](structure_replay.png)、[固定候補](fixed.png)、[日別区間](extra_intervals.png)、[追加学習と幅](trial_comparison.png)は[集計プログラム](local_plots.py)から再生成できる。英語版の画像対応は research_presentation/revision_20261214/evidence_index.md に記載した。

