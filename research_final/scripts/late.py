"""Frozen inference and disjoint COCO validation only. Never submits."""
import os,sys,tempfile,pickle,csv,concurrent.futures as cf
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from rescore import *
sys.path.insert(0,str(P('Final').resolve()))
import build_normalized_unet_notebook as builder, unet_postprocess_filter as up
import torch
cv2.setNumThreads(1);torch.set_num_threads(1)
R=P('research_final/kaggle_artifacts/late');R.mkdir(exist_ok=True)
cfg=json.loads((M/'experiment.json').read_text());filt=W/'postprocess_filter'
check=json.loads((filt/'probabilities_4ch/manifest.json').read_text())
weights={4:W/'width_1/checkpoints/best_calibrated.pt',8:M/'checkpoints/best.pt'}
assert sha(weights[4])==check['checkpoint_sha256'] and sha(weights[8])==json.loads((M/'training_complete.json').read_text())['checkpoint_sha256']
records=cfg['records'];val=[a for a in records if a['split']=='val']
modes={}
for w in weights:
 with (filt/f'tuning_{w}ch.pkl').open('rb') as f:obj=pickle.load(f) # trusted local fitted estimator
 a=obj['filter'];assert a['threshold']==.3 and a['min_area']==a['merge']==20 and a['keep_cutoff']=={4:.26,8:.24}[w]
 modes[w]={f'W{w}F':dict(threshold=.30,merge=20,min_area=20,keep_cutoff=a['keep_cutoff'],model=obj['model'])}
modes[4]['W4R']=dict(threshold=.60,merge=0,min_area=350)
extra='width8reference' in sys.argv
if extra:
 weights={8:weights[8]}
 modes={8:{'W8R':dict(threshold=.55,merge=0,min_area=350)}}
suffix='_W8R' if extra else ''
def data(root):
 d=object.__new__(up.FilamentData);d.root=root;return d
def verify():
 d=data(M);d.annotations=collections.defaultdict(list)
 with ann.open('rb') as f:
  for a in ijson.items(f,'annotations.item',use_float=True):
   if a['image_id'].split('-')[-1] in names:d.annotations[a['image_id']].append(a)
 tests=[]
 for w in weights:
  def prob(r):return (filt/'probabilities_4ch'/(d.stem(r)+'.png')) if w==4 else (M/'predictions'/(d.stem(r)+'_probability.png'))
  scores=up.evaluate(d,val,prob,modes[w],workers=4)
  ref=pd.read_csv(filt/'validation_per_annotator.csv')
  for code,tab in scores.groupby('method'):
   expected=ref[ref.method.str.startswith(str(w)) & ref.method.str.endswith('filter' if code.endswith('F') else 'reference')]
   cols=['pq','pixel_dice','instance_tp','instance_fp','instance_fn'];key=['image','annotator']
   assert len(tab)==len(expected)==249
   np.testing.assert_allclose(tab.sort_values(key)[cols],expected.sort_values(key)[cols],atol=1e-12,rtol=0)
  print(up.summarize(scores).to_string(),flush=True);tests.append(scores)
 pd.concat(tests).to_csv(R/f'validation_replay{suffix}.csv',index=False)
def inference(tmp):
 ns=builder.load_namespace();cls=ns['AnnotatedTrainExperiment'];ex=object.__new__(cls)
 ex.cfg=cfg['filter_config'];ex.multiview=True;ex.reference=ex.reference_postfilter=None
 ex.data=G;ex.out=tmp;ex.signature=cfg['signature']
 for name in ('images','candidates','metadata'):(tmp/'prepared'/name).mkdir(parents=True)
 for a in val[::48]:
  r=dict(a,image_ids=[]);ex.prepare_one(r)
  for key in ['image','candidate']:
   p=ex.paths(r)[key];assert np.array_equal(cv2.imread(str(p),0),cv2.imread(str(M/p.relative_to(tmp)),0)),(p,key)
 print('4 preparation checks passed',flush=True)
 recs=[dict(name=p.name,source=p.relative_to(G).as_posix(),split='test',image_ids=[],output_name=p.stem+'.png') for p in sorted(G.glob('test/**/*.jpeg'))]
 assert len(recs)==180
 d=data(tmp)
 with cf.ThreadPoolExecutor(4) as pool:
  for j,_ in enumerate(pool.map(ex.prepare_one,recs)):
   if (j+1)%30==0:print('prepared',j+1,flush=True)
 result=[]
 for w,ck in weights.items():
  folder=tmp/str(w);up.predict_probabilities(ck,d,recs,folder,batch_size=4,log=lambda t:print(t,flush=True))
  def one(r):
   stem=d.stem(r);prob=up.read_probability(folder/(stem+'.png'));out={}
   for code,params in modes[w].items():
    labels,n=up.predict_instances(d,r,prob,**params)
    rows=[]
    for i in range(1,n+1):
     mask=(labels==i).astype(np.uint8);enc=coco.encode(np.asfortranarray(mask))
     assert mask.any() and np.array_equal(mask,coco.decode(enc))
     rows.append([stem+'_'+str(i),enc['counts'].decode()])
    out[code]=rows
   return out
  with cf.ThreadPoolExecutor(4) as pool:pred=list(pool.map(one,recs))
  for code in modes[w]:
   out=R/(code+'.csv')
   with out.open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f,lineterminator='\n');writer.writerow(['filament_id','segmentation_rle'])
    for group in pred:writer.writerows(group[code])
   check=pd.read_csv(out,keep_default_na=False);assert check.filament_id.is_unique and len(check)>0
   for stem,b in check.groupby(check.filament_id.str.split('_').str[0]):
    assert stem in {d.stem(r) for r in recs}
    enc=[dict(size=[2048,2048],counts=s.encode()) for s in b.segmentation_rle]
    assert sum(map(int,coco.area(enc)))==int(coco.area(coco.merge(enc)))
   result.append(dict(id=code,test_images=len(recs),predicted_images=sum(bool(g[code]) for g in pred),instances=len(check),overlap_pixels=0,sha256=sha(out),checkpoint=sha(ck),classifier=sha(filt/f'tuning_{w}ch.pkl') if code.endswith('F') else '',settings={k:v for k,v in modes[w][code].items() if k!='model'}))
   print(result[-1],flush=True)
   (R/f'preflight{suffix}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 names={P(r['name']).stem for r in val}
 if 'reuse' not in sys.argv or not (R/f'validation_replay{suffix}.csv').exists():verify()
 if 'validate' not in sys.argv:
  with tempfile.TemporaryDirectory(prefix='filament_late_') as folder:inference(P(folder))
