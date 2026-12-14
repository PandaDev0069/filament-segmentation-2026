"""In-memory equivalent of the native notebook's probability serialization and test decoding."""
from local_run import *
from resume_structure import load_namespace,stage,S
from types import SimpleNamespace
ns=load_namespace()
st=SimpleNamespace(settings=dict(threshold=.47,min_area=350))
arms={'E1':'E1_mask','E2':'E2_spine','E3':'E3_connectivity','E4':'E4_affinity','E4CC':'E4_connected_component_control','E5':'E5_reconnection','E6':'E6_candidate_scoring'}
def run(codes,d):
 arm=arms[codes[0]] if codes[0] in ('E1','E2','E3') else 'E4_affinity'
 root=S if arm!='E4_affinity' else stage
 ck=root/'models'/arm/'last.pt'
 payload=torch.load(ck,map_location='cpu',weights_only=False)
 meta=json.loads((root/'models'/arm/'complete.json').read_text())
 assert meta['checkpoint_sha256']==sha(ck) and payload['epoch']==5 and payload['arm']==arm
 assert payload['signature']==json.loads((S/'study.json').read_text())['signature']
 model=ns['StructureUNet'](8)
 model.load_state_dict(payload['model']);model.cuda().eval()
 info=dict(checkpoint=str(ck),checkpoint_sha256=sha(ck),settings=dict(**st.settings,arm=arm),parameters=sum(p.numel() for p in model.parameters()),epoch=5,preprocessing=M.name)
 if 'E6' in codes:
  scorer=pickle.load((stage/'models/candidate_scorer.pkl').open('rb'))
  cutoff=json.loads((stage/'models/candidate_scorer.json').read_text())['cutoff']
 ds=data(temp/M.name)
 def decode(r,pr,ix):
  stem=P(r['name']).stem
  result={}
  for c in codes:
   labels,_,audit=ns['predicted_instances'](st,arm,pr,c in ('E5','E6'),c!='E4CC')
   if c=='E6':
    features=ns['component_features'](labels,pr,ds.image(r))
    if len(features):
     conf=np.clip(scorer.predict(features[ns['FEATURE_NAMES']]),0,1)
     keep=np.zeros(labels.max()+1,bool)
     keep[features.identity.to_numpy()]=conf>=cutoff
     labels=ns['compact_labels'](np.where(keep[labels],labels,0))
   result[c]=encode(stem,labels)
  return result
 ns['load_structure_prediction']=lambda study,a,r:r
 def infer(records,train=False):
  frames=[];pending=collections.deque()
  with torch.inference_mode(),cf.ThreadPoolExecutor(3) as pool:
   for ix,r in enumerate(records):
    a=(d if train else ds).image(r)
    x=torch.from_numpy(a[None,None]).float().div_(255).cuda()
    with torch.autocast('cuda',dtype=torch.float16):res=model(x)
    pr={k:np.rint(v[0].float().sigmoid().cpu().numpy()*65535).astype(np.uint16).astype(np.float32)/65535 for k,v in res.items() if k!='affinity' or arm=='E4_affinity'}
    assert all(np.isfinite(p).all() for p in pr.values())
    if train:
     ref=ns['predicted_instances'](st,arm,pr)[0]
     with np.load(root/'postprocessing'/arm/(P(r['name']).stem+'.npz')) as z:assert np.array_equal(z['labels'],ref)
     continue
    pending.append(pool.submit(decode,r,pr,ix))
    if len(pending)>=4:frames.append(pending.popleft().result())
    if (ix+1)%30==0:print(codes,ix+1,flush=True)
   for f in pending:frames.append(f.result())
  return frames
 infer(val[::48],True)
 frames=infer(recs)
 for c in codes:
  tag=arms[c]
  scores=pd.read_csv(root/'tables'/(tag+'_per_annotator.csv'))
  scores=scores[scores.partition=='evaluation']
  details=dict(info,settings=dict(**info['settings'],decode=tag))
  if c=='E6':details.update(classifier=sha(stage/'models/candidate_scorer.pkl'),cutoff=cutoff)
  save(c,scores.to_dict('records'),[v[c] for v in frames],details)
if __name__=='__main__':
 d=data(M)
 for spec in sys.argv[1:]:
  print('begin',spec,time.ctime(),flush=True);run(spec.split(','),d)

