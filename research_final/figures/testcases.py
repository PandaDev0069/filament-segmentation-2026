"""Compare native COCO submissions on the same unlabelled images."""
from pathlib import Path as P
import numpy as np, pandas as pd
from pycocotools import mask as coco
import collections
D=P('research_final/research_data');root=P('research_final/kaggle_artifacts/late')
au=pd.read_csv(D/'submission_audit.csv')
paths={k:P(au[au.ref==n].iloc[0].path) for k,n in [('Y12',58231453),('H3',58147464)]}
paths['W4F']=root/'W4F.csv'
def submissions():
 d=collections.defaultdict(lambda:collections.defaultdict(list))
 for key,path in paths.items():
  for id,rle in pd.read_csv(path,keep_default_na=False).values:
   d[id.split('_')[0]][key].append(dict(size=[2048,2048],counts=rle.encode()))
 return d
if __name__=='__main__':
 rows=[]
 for stem,methods in submissions().items():
  if len(methods)!=3:continue
  for i,r in enumerate(methods['H3']):
   x,y,w,h=coco.toBbox(r)
   if max(h,w)>280 or max(h,w)<120:continue
   a,b=[coco.iou([r],methods[k],[0]*len(methods[k])).max() for k in ['Y12','W4F']]
   rows.append([stem,int(x+w/2),int(y+h/2),int(w),int(h),round(a,2),round(b,2),round(abs(b-a),2)])
 print(sorted(rows,key=lambda r:-r[-1])[:6])
