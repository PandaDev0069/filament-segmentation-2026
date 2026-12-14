"""Continue only the missing epochs using the original notebook runtime, in an isolated workspace."""
import os,sys,shutil,tempfile
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg')
from rescore import *
sys.path.insert(0,str(P('Final').resolve()))
from build_structure_experiments_notebook import load_namespace
S=F/'structure_controlled_full'
out=P('research_final/local_evaluation')
stage=out/'structure'
temp=P(tempfile.gettempdir())/'filament-local-eval-20261214'
arm='E4_affinity'
def study():
 ns=load_namespace();settings=json.loads((S/'study.json').read_text())
 root=G.resolve()
 st=ns['StructureStudy'](root,stage,settings['settings'],M,ns['discover_reference_cache'](root))
 assert st.signature==settings['signature'] and st.partition==settings['partition']
 threshold=json.loads((S/'postprocessing/shared_mask_threshold.json').read_text())
 prov=threshold['provenance']
 assert prov['training_signature']==st.signature and prov['checkpoint_sha256']==sha(S/'models/E1_mask/last.pt') and threshold['threshold']==.47
 assert prov['calibration_source_sha256']==ns['CALIBRATION_SOURCE_SHA256']
 st.settings['threshold']=threshold['threshold']
 def target(v):
  p=S/'targets'/f'{v}.npz'
  assert p.is_file()
  return p
 st.target_path=target
 return ns,st
def run():
 ns,st=study()
 st.prepare()
 source=S/'models'/arm/'last.pt';dest=stage/'models'/arm/'last.pt'
 dest.parent.mkdir(exist_ok=True)
 if not dest.exists():shutil.copyfile(source,dest)
 print('original checkpoint',sha(source),flush=True)
 model,device,history=ns['train_structure_arm'](st,arm)
 assert len(history)==5
 # Keep large transient predictions in a temporary work tree.
 tmp=temp/'structure';tmp.mkdir(parents=True,exist_ok=True)
 (tmp/'models'/arm).mkdir(parents=True,exist_ok=True)
 shutil.copyfile(dest,tmp/'models'/arm/'last.pt')
 st.out=tmp.resolve()
 ns['infer_structure_arm'](st,arm,model,device)
 del model
 real_load=ns['load_structure_prediction']
 def load(study,a,r):
  from types import SimpleNamespace
  return real_load(SimpleNamespace(out=tmp),a,r)
 st.out=stage.resolve()
 ns['load_structure_prediction']=load
 def score(**kwargs):
  t=ns['evaluate_structure_arm'](st,arm,**kwargs)
  print(t.groupby('partition')[['pq','pixel_dice','sq','rq']].mean(),flush=True)
 score()
 score(affinity_decode=False)
 score(reconnect=True)
 obj,threshold=ns['fit_candidate_scorer'](st)
 score(reconnect=True,scorer=obj,cutoff=threshold)
 print('finished E4-E6',threshold,flush=True)
if __name__=='__main__':run()

