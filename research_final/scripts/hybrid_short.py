"""Recover the full-data, five-epoch hybrid run, verifying the report and all test rows."""
from local_run import *
r=next(P('notebook_runs').glob('solar-filament-kaggle-fixed-5epoch-*/kaggle_native_hybrid_v2_fp32_f14232e039'))
def read(name):return json.loads((r/(name+'.json')).read_text())
info=read('submission_audit');summary=read('report_metrics');cfg=read('config')
assert cfg['mode']=='full' and cfg['dense_epochs']==cfg['detector_epochs']==5
rows=pd.DataFrame(read('report_by_image'))
assert len(rows)==93 and rows.annotators.sum()==153
for k in ('sum_IoU','TP','FP','FN'):assert abs(rows[k].sum()-summary[k])<1e-10
pq=2*rows.sum_IoU.sum()/(2*rows.TP.sum()+rows.FP.sum()+rows.FN.sum())
assert abs(pq-summary['PQ'])<1e-12
tab=rows.rename(columns=dict(TP='tp',FP='fp',FN='fn',sum_IoU='iou'))
tab.to_csv(out/'H5_report.csv',index=False)
p=r/'submission.csv';assert sha(p)==info['sha256'] and {P(b['image']).stem for b in info['per_image']}==seen
check=audit(p);assert check['instances']==info['masks'] and check['predicted_images']==180-info['zero_prediction_images']
for path in list(P('research_final/kaggle_artifacts/submissions').glob('*.csv'))+list(folder.glob('*.csv')):
 if path.stem=='H5':continue
 if len(pd.read_csv(path))==check['instances']:
  def normal(p):return {(k.split('_')[0],m) for k,m in pd.read_csv(p).values}
  assert normal(path)!=normal(p),path
txt=dict(id='H5',test_images=180,**check,source=str(r),pooled_pq=pq,report_views=153,settings=summary['recipe'],epoch=5,classifier=sha(r/'quality_model.joblib'),models={m.relative_to(r).as_posix():sha(m) for m in (r/'selection_models').rglob('best.pt')})
shutil.copyfile(p,folder/'H5.csv')
(folder/'H5.json').write_text(json.dumps(txt,indent=2))
print(txt,flush=True)

# Independently replay the original selection over cached candidate sets.
import joblib
sys.path.insert(0,str(r.parent.resolve()))
import filament_gpu_worker as worker
fitted=joblib.load(r/'quality_model.joblib');cfg=summary['recipe']
truth=read('manifest')['splits']
submission=collections.defaultdict(list)
for ident,mask in pd.read_csv(p).values:submission[ident.split('_')[0]].append(mask)
for group in ['report','test']:
 cache=next(r.glob('predictions/*/'+group+'/candidates_*'))
 stats=[]
 for row in truth[group]:
  name=row['stem']
  candidates=worker.load_json(cache/(name+'.json'))
  pred=worker.select_instances(worker.recipe_candidates(candidates,cfg['set']),cfg,fitted)
  if group=='report':
   for i,view in enumerate(row['views']):stats.append([name,i,*worker.metric_counts(view['rles'],pred)])
  else:assert sorted(m['counts'] for m in pred)==sorted(submission[name]),name
 if group=='report':
  assert len(stats)==153
  tb=pd.DataFrame(stats,columns=['stem','view','iou','tp','fp','fn'])
  np.testing.assert_allclose(tb[['iou','tp','fp','fn']].sum(),tab[['iou','tp','fp','fn']].sum(),atol=1e-10,rtol=0)
  tb.to_csv(out/'H5_report_views.csv',index=False)
 print(group,'replayed',len(truth[group]),flush=True)

