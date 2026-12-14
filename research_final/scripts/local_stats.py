"""Paired image means over fixed validation. Resample whole dates with multiplicity."""
import pandas as pd,numpy as np,json
from pathlib import Path as P
f=P('research_final');a=f/'local_evaluation';old=f/'kaggle_artifacts/late'
def load(k):
 path=a/f'{k}_validation.csv'
 if path.exists():t=pd.read_csv(path)
 else:
  t=pd.read_csv(old/('validation_replay_W8R.csv' if k=='W8R' else 'validation_replay.csv'))
  t=t[t.method.eq(k)]
 assert len(t)==249 and t.image.nunique()==145 and t.annotator.nunique()==249,k
 return t.set_index(['image','annotator']).sort_index()
def masks(k):
 b=a/'submissions'/f'{k}.csv'
 x=pd.read_csv(b if b.exists() else old/b.name)
 return set(zip(x.filament_id.str.split('_').str[0],x.segmentation_rle))
def pair(l,r,subset=False):
 x,y=load(l),load(r)
 assert x.index.equals(y.index) and x.gt_instances.equals(y.gt_instances)
 d=(y.pq-x.pq).groupby(level=0).mean()
 days=d.groupby(d.index.str[:8]);v=days.sum().values;n=days.size().values
 assert len(v)==131
 indexes=np.random.default_rng(20261214).integers(0,len(v),(10000,len(v)))
 lo,hi=np.quantile(v[indexes].sum(1)/n[indexes].sum(1),[.025,.975])
 z=dict(before=l,after=r,pq_before=x.pq.groupby(level=0).mean().mean(),pq_after=y.pq.groupby(level=0).mean().mean(),delta=d.mean(),low=lo,high=hi,up=(d>1e-12).sum(),tie=(abs(d)<=1e-12).sum(),down=(d< -1e-12).sum())
 for j in ['tp','fp','fn']:
  z[j]=int((y['instance_'+j]-x['instance_'+j]).sum())
 if subset:
  u,w=masks(l),masks(r)
  z.update(retained_test=len(w&u),new_test=len(w-u),removed_test=len(u-w))
  print('subset',l,r,z['new_test'],len(w))
 return z
ls=[pair('C','U'),pair('U','UC'),pair('TP','TC'),pair('E1','E2'),pair('E2','E3'),pair('E3','E4CC'),pair('E4CC','E4'),pair('E4','E5')]
if (a/'E6_validation.csv').exists():ls.append(pair('E5','E6',True))
for w in ('W4','W8'):
 for b,c in [('R','P'),('P','F'),('G','F')]:
  ls.append(pair(w+b,w+c,b=='G'))
tab=pd.DataFrame(ls)
tab.to_csv(a/'paired.csv',index=False);print(tab.round(5).to_string(index=False))

