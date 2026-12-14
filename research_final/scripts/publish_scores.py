"""Insert confirmed late results into both publications, including the oral comparison."""
from score_tables import *
from pathlib import Path as P
import re
en=P('research_presentation/revision_20261214')
assert len(official)==30 and all(x['status'].endswith('.COMPLETE') for x in official.values())
def replace(p,left,right,s):
 path=P(p);src=path.read_text(encoding='utf-8-sig')
 i=src.index(left);j=src.index(right,i)
 path.write_text(src[:i]+s+'\n\n'+src[j:],encoding='utf-8')
a,b,c=[scores(k)[-1] for k in ('H5','REPLAY','TREE')]
def num(t,ja=False):
 return ('零点' if ja else 'zero point ')+('' if ja else ' ').join(('零一二三四五六七八九' if ja else 'zero one two three four five six seven eight nine'.split())[int(x)] for x in t.split('.')[1])
top=max(float(a),float(b),float(c))
if top>.35:raise RuntimeError('Investigate higher private score')
wrap='Both tie the original private high. The single member uses half as many dense tile evaluations as the pair.' if top==.35 else 'The original hybrid still has the highest private score in this comparison.'
ja='この二つは、締切前の最高点に並びました。' if top==.35 else 'いずれも、当初の最高点を下回りました。'
text=f"""## 30 · Replaying the hybrid models on the test set

Read the private scores in the last column. The short five-epoch run used the full training partition. It scored {num(a)}. We also reproduced two experiments on saved report maps, then ran their models on the complete test set. The single member scored {num(b)} and the dense average scored {num(c)}. The search that considered component trees selected a dense average, so this score belongs to that choice. {wrap}"""
replace(en/'narration_script.md','## 30 ·','## 31 ·',text)
text=f"""## 38　複合モデルをテスト画像で再検証する

右端の非公開スコアをご覧ください。一番上は、学習用の画像をすべて使い、五エポックだけ学習した結果です。得点は{num(a,True)}でした。

三行目と四行目は、手元に残っていた実験です。九十三枚で元の評価を再現し、テスト画像も推論しました。単一のモデルは{num(b,True)}、二つのモデルの平均は{num(c,True)}です。木構造を使う方法も探索しましたが、採用されたのは、画素ごとの確率の平均です。{ja}"""
replace(root/'narration/narration_script_ja.md','## 38　','## 39　',text)
text=f"""研究室内で既存予測を再評価した複合モデルについて、単一モデルの報告用 PQ 0.4245、確率平均の 0.4344 を再現した。木構造を含む探索で採用されたのは確率平均である。テスト180枚での非公開スコアは単一モデル {b}、確率平均 {c} であった。保存されていた5エポック学習の完全な提出出力も復元し、非公開 {a} を得た。今回の追加26件と先行する4件はいずれも、締切前の最高点 0.35 を超えなかった。"""
replace(root/'papers/filaments_ja.md','研究室内で既存予測を','---',text)
s=en/'research_summary.md';src=s.read_text(encoding='utf-8-sig')
items=[('H5','Five-epoch hybrid'),('H2','Original H2'),('REPLAY','One saved member'),('TREE','Dense mean selected in tree search'),('H3','Revised H3')]
body='|Hybrid pipeline|Report PQ|Public|Private|Submission|\n|---|---:|---:|---:|---|\n'
for k,label in items:
 rec=official[k]['ref'] if k in official else history[k]['submission']
 body+=f"|{label}|{pq(k)}|{'|'.join(scores(k))}|{rec}|\n"
body+='\nThe short run and the two alternate recipes were submitted after the deadline. The three use exactly the same report image IDs as H2. None of the 30 late submissions exceeded the original private high of 0.35. Platform scores are rounded. The local values use full precision before display.'
i=src.index('HYBRID_TABLE') if 'HYBRID_TABLE' in src else src.index('|Hybrid pipeline|')
s.write_text(src[:i]+body+'\n\n'+src[src.index('## Statistical interpretation'):],encoding='utf8')
print('Private',a,b,c,'max late',max(float(v['privateScore']) for v in official.values()))

