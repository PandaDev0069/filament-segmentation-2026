"""No network. Independent archive integrity, paired pooled comparisons and claim checks."""
from stats import *
import re,gzip,sys,csv
from functools import lru_cache
base=D.parent;art=base/'kaggle_artifacts';paper=(base/'papers/filaments_ja.md').read_text(encoding='utf-8-sig')
def df(p):return pd.read_csv(p,keep_default_na=False,dtype=str)
def report(a,file):pd.DataFrame(a).to_csv(base/'reports'/file,index=False,encoding='utf-8-sig')
reg=df(D/'experiment_registry.csv').set_index('id');assert reg.index.is_unique
assert set(reg[reg.in_main=='False'].index)==set(df(D/'exclusions.csv').id)
assert not (set(reg.depends_on)-{''})-set(reg.index)
assert all(P(p).is_file() for col in ['evidence','cross_reference'] for p in reg[col] if p)
a=df(art/'download_manifest.csv')
@lru_cache(None)
def digest(p):return sha(P(p))
for r in a[a.sha256!=''].itertuples():assert digest(r.destination)==r.sha256,r.destination
v=df(art/'versions.csv');s=df(art/'sessions.csv');assert len(s)==81 and len(v)==89
for r in v.itertuples():
 assert digest(r.path)==r.sha256
 if r.path.endswith('.ipynb'):assert isinstance(read(P(r.path))['cells'],list)
for file in set(s.log)-{''}:
 with gzip.open(file,'rb') as f:
  while f.read(65536):pass
print('Manifest checks',sum(a.sha256!=''),'rows,',digest.cache_info().currsize,'files.',len(v),'sources.',len(s),'sessions.')
# No secret contents or query strings printed. Keep this scan limited to local evidence.
patterns=re.compile(rb'(?<![A-Za-z0-9])(?:KGAT_[a-z0-9_-]{12,}|ghp_[a-z0-9]{26,}|hf_[a-z0-9]{25,}|AKIA[A-Z0-9]{16}|(?i:bearer\s+|(?:api[_-]?key|kaggle_key|access_token|password)[ =:\x22\x27\\]+)[a-z0-9._/-]{18,}|[?&]X-Goog-Signature=[A-Fa-f0-9]{32,})')
hits=set()
for folder in [art,D,base/'reports']:
 for p in folder.rglob('*'):
  if p.suffix not in ('.csv','.json','.md','.txt','.gz','.py','.ipynb','.jsonl','.yaml','.log'):continue
  with (gzip.open(p,'rb') if p.suffix=='.gz' else p.open('rb')) as f:
   tail=b''
   for chunk in iter(lambda:f.read(65536),b''):
    if patterns.search(tail+chunk):hits.add(p.as_posix());break
    tail=chunk[-150:]
print('Potential secret matches by filename',sorted(hits));assert not hits
checks=[]
def confirm(k,field,x,printed=4,required=True):
 n=float(reg.at[k,field]);assert abs(n-x)<1e-11,(k,field,x,n)
 val=f'{n:.{printed}f}';assert not required or val in paper,(k,val)
 checks.append(dict(id=k,field=field,computed=x,registry=n,formatted=val,in_paper=val in paper))
scores=df(art/'submissions.csv').set_index('ref')
for k,r in reg[reg.submission!=''].iterrows():
 if k.startswith('LATE'):continue
 raw=scores.loc[r.submission]
 for f in ['public','private']:
  if raw[f+'Score']:confirm(k,f,float(raw[f+'Score']),2,False)
  else:assert r[f]==''
assert set(scores.index)==set(reg[reg.stage!='late verification'].submission)-{''}
d=pd.read_csv(D/'mask_recalculation.csv')
for k,z in d.groupby('code'):
 q=z.groupby('image').mean(numeric_only=True).mean()
 for x,y in [('pq','pq'),('dice','pixel_dice')]:confirm(k,x,q[y],required=k!='M')
 for x in ['tp','fp','fn']:assert z['instance_'+x].sum()==int(reg.at[k,x])
a=d.groupby(['image','code'])[['pq','pixel_dice']].mean().unstack()
delta=a.xs('U',axis=1,level=1)-a.xs('C',axis=1,level=1)
assert (delta.pixel_dice>0).sum()==128 and (delta.pq>0).sum()==92 and ((delta.pq<0)&(delta.pixel_dice>0)).sum()==37
print('Delta extrema',delta.pixel_dice.idxmax(),delta.pixel_dice.idxmin())
q=pd.read_csv(B/'analysis/validation_instance_failure_diagnostics.csv').sum(numeric_only=True)
assert list(q[['fp_small','tp_small','fn','fn_foreground_coverage_at_least_80pct']])==[2751,7,889,133]
s=pd.read_csv(W/'postprocess_filter/validation_per_annotator.csv')
for i,(key,z) in enumerate(s.groupby('method',sort=False)):
 k='W'+key[0]+('R' if key.endswith('reference') else 'F' if key.endswith('filter') else 'P')
 assert len(z)==249 and set(z.image)==set(d.image)
 q=z.groupby('image').mean(numeric_only=True).mean()
 for x,y in [('pq','pq'),('dice','pixel_dice')]:confirm(k,x,q[y])
 for x in ['tp','fp','fn']:assert z['instance_'+x].sum()==int(reg.at[k,x])
for i in range(1,4):
 k='E'+str(i);p=next((F/'structure_controlled_full/tables').glob(k+'*per_annotator.csv'));z=pd.read_csv(p);z=z[z.partition=='evaluation']
 assert set(z.image)==set(d.image);confirm(k,'pq',z.groupby('image').pq.mean().mean())
rset=None
for k in ['Y7','Y8','Y9','Y10','Y12']:
 y=pd.read_csv(reg.at[k,'evidence']);assert len(y)==122 and y.file_name.nunique()==72
 if rset is None:rset=set(y.image_id)
 assert set(y.image_id)==rset
 confirm(k,'pq',y.matched_iou_sum.sum()/(y.tp.sum()+.5*(y.fp.sum()+y.fn.sum())))
print('Verified paired detector views',len(rset))
h=[]
for k,slug in [('H2','solar-filament-notebook'),('H3','filament-v3-warm-start-pilot')]:
 path=art/'outputs'/slug/'v3'
 r=pd.read_json(path/'report_by_image.json').set_index('stem').sort_index()
 assert r.annotators.sum()==153 and r.date.nunique()==79
 assert read(path/'submission_audit.json')['sha256']==df(D/'submission_audit.csv').set_index('ref').loc[reg.at[k,'submission'],'sha256']
 confirm(k,'pq',r.sum_IoU.sum()/(r.TP.sum()+.5*(r.FP.sum()+r.FN.sum())))
 if h:pd.testing.assert_frame_equal(r[['date','annotators']],h[0][['date','annotators']])
 h.append(r)
# Resample whole observing days. Recompute the ratio of sums with the same draws for both.
draws=np.random.default_rng(20261213).integers(0,79,size=(10000,79))
def pool(r):
 b=r.groupby('date')[['sum_IoU','TP','FP','FN']].sum().values[draws].sum(axis=1)
 return b[:,0]/(b[:,1]+.5*(b[:,2]+b[:,3]))
low,high=np.quantile(pool(h[1])-pool(h[0]),[.025,.975])
v=dict(seed=20261213,samples=10000,days=79,images=93,records=153,comparison='H3 - H2, pooled PQ',delta=float(reg.at['H3','pq'])-float(reg.at['H2','pq']),lower=low,upper=high)
(D/'hybrid_bootstrap.json').write_text(json.dumps(v,indent=2));print(v)
for f in ['BOX','SAM']:confirm(f,'pq',read(P(reg.at[f,'evidence']))['refiner_best']['PQ'])
for code in ['NAN','YS','CUSTOM','FULL','Y1','T_precision_loss','TC','UC','P00','P06','P08','P09']:
 field='dice' if code.startswith('P') else 'pq';n=float(reg.at[code,field])
 assert (f'{n:.6f}' if code=='NAN' else f'{n:.4f}') in paper,code
pre={r['id']:r for p in (art/'late').glob('preflight*.json') for r in read(p)}
for r in df(art/'late/scores.csv').itertuples():
 k=r.fileName[:-4];x=pre[k];assert x['sha256']==sha(art/'late'/r.fileName)
 assert r.status.endswith('.COMPLETE') and reg.at['LATE_'+k,'submission']==r.ref
 for m in ['public','private']:confirm('LATE_'+k,m,float(getattr(r,m+'Score')),2)
 a=df(art/'late'/r.fileName);assert len(a)==x['instances'] and a.filament_id.is_unique
 for stem,group in a.groupby(a.filament_id.str.split('_').str[0]):
  enc=[dict(size=[2048,2048],counts=s.encode()) for s in group.segmentation_rle]
  assert int(coco.area(coco.merge(enc)))==sum(int(v) for v in coco.area(enc))
report(checks,'score_checks.csv')
print('Compared',len(checks),'scores. Late files disjoint. Archive checks passed.')



