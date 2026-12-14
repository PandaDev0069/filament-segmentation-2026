from rescore import *
A=P('research_final/kaggle_artifacts')
H=P('Best/analysis_2026_11_08');J=P('Best/analysis_2026_11_09')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def subs():
 files=pd.read_csv(A/'submission_files.csv');subs=pd.read_csv(A/'submissions.csv',dtype={'scriptVersionId':str});assert len(files)==len(subs)==32
 ss=[];hashes={}
 for i in files.sort_values('ref').itertuples():
  assert sha(P(i.path))==i.sha256
  pred=pd.read_csv(i.path,keep_default_na=False)
  by=collections.defaultdict(list)
  for k,r in pred.iloc[:,:2].values:
   if r:by[k.split('_')[0]].append({'size':[2048,2048],'counts':r.encode()})
  overlaps=[int(np.sum(coco.area(g)))-int(coco.area(coco.merge(g))) for g in by.values()]
  ss.append([i.ref,len(by),sum(map(len,by.values())),sum(o>0 for o in overlaps),sum(overlaps),hashes.get(i.sha256,'')])
  hashes.setdefault(i.sha256,i.ref)
 result=subs.merge(files).merge(pd.DataFrame(ss,columns='ref predicted_images masks overlapping_images repeated_pixels duplicate_of'.split()))
 result.to_csv(D/'submission_audit.csv',index=False,encoding='utf-8-sig')
 print(result.groupby(['status',result.overlapping_images.gt(0)]).size(),result.sha256.nunique(),result[result.duplicate_of!=''][['ref','duplicate_of']])
 assert (result.overlapping_images.gt(0)==result.status.eq('ERROR')).all()
def stats():
 m=pd.read_csv(D/'mask_recalculation.csv');post=W/'postprocess_filter'
 p=pd.read_csv(post/'validation_per_annotator.csv');t=pd.read_csv(post/'validation_summary.csv',index_col=0)
 rank={}
 for name,group in m.groupby('code'):
  rank[name]=group.groupby('image')[['pq','pixel_dice']].mean()
 for i,(key,a) in enumerate(t.iterrows()):
  g=p[p.method==key];b=g.groupby('image')[['pq','pixel_dice']].mean()
  assert len(b)==145 and len(g)==249
  np.testing.assert_allclose(a[['pq','pixel_dice']].astype(float),b.mean(),atol=1e-12,rtol=0)
  for c in ['instance_tp','instance_fp','instance_fn']:assert a[c]==g[c].sum()
  rank['W'+key[0]+'RPF'[i%3]]=b
 pd.testing.assert_frame_equal(rank['M'],rank['W8R'],atol=1e-12)
 s=F/'structure_controlled_full/tables';part=pd.read_csv(s/'partition.csv')
 assert part.groupby('date').partition.nunique().max()==1
 assert part.partition.value_counts().to_dict()==dict(fit=447,evaluation=145,calibration=115)
 for i in range(1,4):
  path=next(s.glob(f'E{i}*per_annotator.csv'));a=pd.read_csv(path)
  g=a[a.partition=='evaluation'].groupby('image')[['pq','pixel_dice']].mean()
  b=pd.read_csv(next(s.glob(f'E{i}*per_image.csv')))
  pd.testing.assert_frame_equal(g,b[b.partition=='evaluation'].set_index('image')[g.columns].sort_index(),atol=1e-12)
  rank[f'E{i}']=g
 rng=np.random.default_rng(20261213);rows=[]
 for old,new in [('C','U'),('W4R','W4P'),('W4P','W4F'),('W4R','W4F'),('W8R','W8P'),('W8P','W8F'),('W8R','W8F'),('W8F','W4F'),('E1','E2'),('E1','E3')]:
  z=rank[new]-rank[old];assert len(z)==145 and not z.isna().any().any()
  g=z.groupby(z.index.str[:8]);total=g.sum().values;count=g.size().values
  assert len(count)==131
  draws=rng.integers(0,len(count),(10000,len(count)))
  boot=total[draws].sum(1)/count[draws].sum(1)[:,None]
  for j,metric in enumerate(z):
   lo,hi=np.quantile(boot[:,j],[.025,.975])
   rows.append([old,new,metric,z[metric].mean(),lo,hi,(z[metric]>1e-12).sum(),(z[metric]<-1e-12).sum()])
 pd.DataFrame(rows,columns='base comparison metric delta lower upper improved worse'.split()).to_csv(D/'paired_by_date.csv',index=False)
 print(pd.read_csv(D/'paired_by_date.csv').round(5).to_string(index=False))
 for root in [B,M]:
  by=pd.read_csv(root/'tables/metrics_per_annotator.csv').groupby(['split','method','image'])[['pq','pixel_dice']].mean().groupby(level=[0,1]).mean()
  np.testing.assert_allclose(by,pd.read_csv(root/'tables/summary.csv').set_index(['split','method'])[by.columns].sort_index(),atol=1e-12)
 v=read(J/'v3_paired_report_comparison.json')
 for k in ['old','new']:
  a=v[k];assert abs(a['PQ']-a['sum_IoU']/(a['TP']+.5*(a['FP']+a['FN'])))<1e-13
 a=pd.read_json(next((H/'latest_kaggle_output').glob('*/report_by_image.json')))
 assert len(a)==93 and a.date.nunique()==79
 for k in ['TP','FP','FN','sum_IoU']:assert abs(a[k].sum()-v['old'][k])<1e-10
 assert abs(read(J/'sam_baseline_exact_check.json')['PQ']-v['new']['PQ'])<1e-12
if __name__=='__main__':stats();subs()

