"""Compare masks as unordered sets of image name and RLE, ignoring arbitrary instance numbering."""
from pathlib import Path as P
import csv,collections,json,itertools,hashlib
f=P('research_final');a=f/'local_evaluation';k=f/'kaggle_artifacts'
def masks(p):
 with p.open(encoding='utf-8-sig') as file:
  return collections.Counter((r['filament_id'].split('_')[0],r['segmentation_rle']) for r in csv.DictReader(file))
paths=[*sorted((k/'submissions').glob('*.csv')),*sorted((k/'late').glob('W*.csv')),*sorted((a/'submissions').glob('*.csv'))]
xs={r['ref']:masks(P(r['path'])) for r in csv.DictReader((f/'research_data/submission_audit.csv').open(encoding='utf-8-sig'))}
xs.update({p.stem:masks(p) for p in paths if not p.stem.isdigit()})
rows=[]
for i,j in itertools.combinations(xs,2):
 x,y=xs[i],xs[j]
 n=sum((x&y).values());l=sum(x.values());r=sum(y.values())
 rows.append([i,j,l,r,n,l-n,r-n,x==y])
 if (x==y and not j.isdigit()) or (i=='58098330' and j in ('REPLAY','TREE','H5')):print(rows[-1])
with (a/'mask_equivalence.csv').open('w',encoding='utf-8-sig',newline='') as file:
 w=csv.writer(file);w.writerow('left right left_masks right_masks common left_only right_only equal'.split());w.writerows(rows)
print(len(xs),len(rows),'comparisons')

