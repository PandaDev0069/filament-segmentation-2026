"""Reproduce the local REPLAY and TREE experiments against the 93-image report, then infer new test outputs."""
from local_run import *
from importlib.util import spec_from_file_location,module_from_spec
import joblib
def module(name,p):
 spec=spec_from_file_location(name,p);mod=module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
base=P('Best/analysis_2026_11_08')
old=next((base/'latest_kaggle_output').glob('kaggle_native*'))
legacy=module('legacy_v2',base/'latest_executed_runtime.py')
v=module('frozen_v3',base.parent/'pq50_v3_runtime.py')
work=temp/'hybrid';work.mkdir(parents=True,exist_ok=True)
which={'REPLAY':'saved_prediction_benchmark','TREE':'component_tree_benchmark'}
recipes={};estimators={};details={}
def confirm(c):
 root=base/which[c]
 manifest=v.load_json(root/'manifest.json')
 assert set(r['stem'] for r in manifest['splits']['test'])==seen
 qual=root/'quality_model.joblib'
 model=estimators[c]=joblib.load(qual)
 recipe=recipes[c]=v.load_json(root/'frozen_calibration_recipe.json')
 expect=v.load_json(root/'report_metrics.json')
 assert expect['recipe']==recipe and len(manifest['splits']['report'])==93
 stats=[];directory=next((root/'report_maps').glob('candidates_*'))
 for s in manifest['splits']['report']:
  choices=v.load_json(directory/(s['stem']+'.json'))
  pred=v.select_instances(v.recipe_candidates(choices,recipe['set']),recipe,model)
  for ix,row in enumerate(s['views']):
   stats.append([s['stem'],ix,*v.metric_counts(row['rles'],pred)])
 tab=pd.DataFrame(stats,columns=['stem','view','iou','tp','fp','fn']);assert len(tab)==153
 tab.to_csv(out/(c+'_report.csv'),index=False)
 scored=v.summarize(tab[['iou','tp','fp','fn']].sum().values)
 assert abs(scored['PQ']-expect['PQ'])<1e-12
 details[c]=dict(pooled_pq=scored['PQ'],report_views=len(tab),settings=recipe,classifier=sha(qual),source=str(root))
 print('verified',c,scored,flush=True)
def run():
 for c in which:confirm(c)
 if 'validate' in sys.argv:return
 model=[]
 for i in [1,0]:
  ck=old/f'selection_models/dense_{i}/best.pt'
  state=legacy.load_dense_checkpoint(ck)
  net=legacy.build_dense(state['spec'],pretrained=False);net.load_state_dict(state['state'])
  model.append(net.cuda().eval())
  for k in (which if i==1 else ['TREE']):details[k]['member_'+str(i)]=sha(ck)
 config=v.load_json(old/'config.json')
 assert [config[a] for a in ('tile_size','tile_overlap','inference_batch','tta')]==[1024,256,2,4]
 # Run the two branches from the same normalized test pixels. Their report inference batch sizes differ.
 device=torch.device('cuda:0')
 for ix,r in enumerate(recs):
  stem=P(r['name']).stem
  if all((work/(stem+c+'.json')).exists() for c in which):continue
  cache=work/(stem+'.png');image,_=v.normalize_solar(v.read_gray(str(G/r['source'])))
  assert cv2.imwrite(str(cache),image)
  first=legacy.dense_predict(model[0],image,device,1024,256,1,4)
  for c in which:
   if c=='REPLAY':pr=first;var='v1'
   else:
    second=legacy.dense_predict(model[1],image,device,1024,256,1,4)
    pr=first/2+second/2;var='avg'
   assert np.isfinite(pr).all()
   prob=work/'current.npz'
   np.savez(prob,schema=3,variant=var,prob=v.quantize_probabilities(pr),member_prob=np.empty(0,np.uint8))
   rec=recipes[c];sets=v.candidate_sets(dict(cache=str(cache)),prob,[float(rec['set'].split('_')[-1])],maximum=192)
   pred=v.select_instances(v.recipe_candidates(sets,rec['set']),rec,estimators[c])
   (work/(stem+c+'.json')).write_text(json.dumps([[stem+'_'+str(j),m['counts']] for j,m in enumerate(pred,1)]))
  if (ix+1)%5==0 or ix==0:print(ix+1,time.ctime(),flush=True)
 for c in which:
  rows=[json.loads((work/(P(r['name']).stem+c+'.json')).read_text()) for r in recs]
  save(c,None,rows,details[c])
if __name__=='__main__':run()

