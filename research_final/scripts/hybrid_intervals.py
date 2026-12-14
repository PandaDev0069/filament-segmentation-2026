"""Pair frozen hybrid reports by observation date and re-pool overlaps within each resample."""
import numpy as np,pandas as pd,json
from pathlib import Path as P
r=P('research_final/local_evaluation');b=P('Best/analysis_2026_11_08')
keys=['iou','tp','fp','fn']
def get(k):
 if k in ('H2','H3'):
  p=P('research_final/kaggle_artifacts/outputs')/('solar-filament-notebook' if k=='H2' else 'filament-v3-warm-start-pilot')
  d=pd.DataFrame(json.loads((p/'v3/report_by_image.json').read_text())).rename(columns=dict(sum_IoU='iou',TP='tp',FP='fp',FN='fn'))
 else:d=pd.read_csv(r/(k+'_report.csv'))
 d=d.groupby('stem')[keys].sum().sort_index();assert len(d)==93
 return d
def pq(t):
 i,tp,fp,fn=t.T;return 2*i/(2*tp+fp+fn)
base=get('H2');x=np.random.default_rng(20261214).integers(0,79,(10000,79))
rows=[]
for k in ['H2','H5','REPLAY','TREE','H3']:
 t=get(k);assert base.index.equals(t.index)
 assert np.array_equal(t.tp+t.fn,base.tp+base.fn)
 z=t.groupby(t.index.str[:8]).sum().values
 assert z.shape==(79,4)
 boot=pq(z[x].sum(axis=1));score=pq(z.sum(axis=0))
 if k=='H2':control=boot;ref=score
 lo,hi=np.quantile(boot-control,[.025,.975])
 rows.append([k,score,score-ref,lo,hi,*z.sum(axis=0)])
t=pd.DataFrame(rows,columns=['code','pq','delta_H2','lower','upper',*keys]);t.to_csv(r/'hybrid_intervals.csv',index=False);print(t.round(5).to_string(index=False))

