"""Data shared by the Japanese and English presentation renderers."""
from pathlib import Path as P
import json,csv
root=P('research_final')
def records(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
official={r['fileName'][:-4]:r for p in [root/'local_evaluation/scores.csv',root/'kaggle_artifacts/late/scores.csv'] for r in records(p)}
history={r['id']:r for r in records(root/'research_data/experiment_registry.csv')}
meta={p.stem:json.loads(p.read_text()) for p in (root/'local_evaluation/submissions').glob('*.json')}
def pq(k):
 x=meta.get(k,{})
 return f"{float(x.get('pq',x.get('pooled_pq',history.get(k,{}).get('pq',0)))):.4f}"
def scores(k):
 if k in ('H2','H3'):return [history[k]['public'],history[k]['private']]
 return [official.get(k,{}).get(f+'Score') or '…' for f in ['public','private']]
def structure(ja=False):
 return [['条件','公開','非公開'] if ja else ['Run','Public','Private']]+[[k,*scores(k)] for k in 'E1 E2 E3 E4CC E4 E5 E6'.split()]
def hybrids(ja=False):
 labels=['5エポック学習','元の複合モデル H2','単一モデルを再利用','密な予測の平均','改訂版 H3'] if ja else ['Five-epoch hybrid','Original hybrid H2','One member','Dense mean','Revised hybrid H3']
 return [['方式','報告用 PQ','公開','非公開'] if ja else ['Pipeline','Report PQ','Public','Private']]+[[lab,pq(k),*scores(k)] for lab,k in zip(labels,['H5','H2','REPLAY','TREE','H3'])]
def tuned(ja=False):
 labels=['古典候補','基準 U','基準 U・調整後','損失変更','損失変更・調整後'] if ja else ['Classical','U-Net','U-Net calibrated','Loss variant','Loss calibrated']
 return [['手法','確率','面積下限','検証 PQ','公開','非公開'] if ja else ['Method','Threshold','Area, px','Val. PQ','Public','Private']]+[[t,u,v,pq(k),*scores(k)] for k,t,u,v in zip(['C','U','UC','TP','TC'],labels,['—','0.50','0.70','0.50','0.55'],['—','0','350','0','350'])]
def selectors(ja=False):
 return [['条件','幅4','幅8'] if ja else ['Private','Width 4','Width 8']]+[[tag,scores('W4'+k)[1],scores('W8'+k)[1]] for k,tag in zip('RPGF',['R 基準','P 調整','G 全候補','F 選別'] if ja else ['R   Ref.','P   Tuned','G   All','F   Kept'])]

