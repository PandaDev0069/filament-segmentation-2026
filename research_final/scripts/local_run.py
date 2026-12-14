"""Re-evaluate saved native checkpoints. Builds prediction CSVs only. No upload."""
from local_prepare import *
import time,shutil
folder=out/'submissions';folder.mkdir(exist_ok=True)
seen={P(r['name']).stem for r in recs}
keys=['pq','pixel_dice','instance_tp','instance_fp','instance_fn']
def setup():
 d=data(M);d.annotations=collections.defaultdict(list)
 names={P(r['name']).stem for r in val}
 with ann.open('rb') as f:
  for a in ijson.items(f,'annotations.item',use_float=True):
   if a['image_id'].split('-')[-1] in names:d.annotations[a['image_id']].append(a)
 from functools import lru_cache
 original=d.truth
 mapping={r['name']:r for r in val}
 cached=lru_cache(maxsize=None)(lambda n:original(mapping[n]))
 d.truth=lambda r:cached(r['name'])
 return d
def encode(stem,labels):
 # COCO runs in column-major order. Process foreground indices only.
 y,x=np.nonzero(labels);v=labels[y,x];idx=x*2048+y;order=np.lexsort((idx,v))
 rows=[]
 if not idx.size:return rows
 for i,a in enumerate(np.split(idx[order],np.flatnonzero(np.diff(v[order]))+1),1):
  assert labels[a[0]%2048,a[0]//2048]==i
  starts=np.r_[True,np.diff(a)!=1]
  bounds=np.stack([a[starts],a[np.r_[starts[1:],True]]+1],1).ravel()
  counts=np.diff(np.r_[0,bounds,labels.size]).tolist()
  if counts[-1]==0:counts.pop()
  e=coco.frPyObjects([dict(size=[2048,2048],counts=counts)],2048,2048)[0]
  assert int(coco.area(e))==len(a)
  rows.append([stem+'_'+str(i),e['counts'].decode()])
 return rows
def parse(s):
 i=0;c=[]
 while i<len(s):
  x=k=0
  while True:
   y=ord(s[i])-48;i+=1;assert 0<=y<=63;x|=(y&31)<<(5*k);k+=1
   if not y&32:break
  if y&16:x-=1<<(5*k)
  if len(c)>2:x+=c[-2]
  c.append(x)
 assert sum(c)==4194304 and min(c)>=0 and sum(c[1::2])>0
 return c
def audit(p):
 samples=pd.read_csv(p,keep_default_na=False)
 assert list(samples)==['filament_id','segmentation_rle'] and samples.filament_id.is_unique and len(samples)>0
 images=0
 for stem,g in samples.groupby(samples.filament_id.str.split('_').str[0]):
  assert stem in seen
  images+=1
  for rle in g.segmentation_rle:parse(rle)
  enc=[dict(size=[2048,2048],counts=rle.encode()) for rle in g.segmentation_rle]
  union=coco.merge(enc)
  assert sum(map(int,coco.area(enc)))==int(coco.area(union))
  assert coco.encode(np.asfortranarray(coco.decode(union)))['counts']==union['counts']
 return dict(instances=len(samples),predicted_images=images,sha256=sha(p),overlap_pixels=0)
def save(code,frames,groups,details):
 assert len(groups)==180
 p=folder/(code+'.csv')
 with p.open('w',encoding='utf-8',newline='') as f:
  writer=csv.writer(f,lineterminator='\n');writer.writerow(['filament_id','segmentation_rle'])
  for rows in groups:writer.writerows(rows)
 record=dict(id=code,test_images=180,**audit(p),**details)
 if frames is not None:
  tab=pd.DataFrame(frames)
  assert len(tab)==249 and tab.image.nunique()==145
  tab.to_csv(out/(code+'_validation.csv'),index=False)
  means=tab.groupby('image')[keys].mean().mean()
  record.update(pq=float(means.pq),dice=float(means.pixel_dice),total_tp=int(tab.instance_tp.sum()),total_fp=int(tab.instance_fp.sum()),total_fn=int(tab.instance_fn.sum()))
 print(record,flush=True)
 (folder/(code+'.json')).write_text(json.dumps(record,indent=2))
def y9():
 a=P('research_final/kaggle_artifacts/outputs/solar-filament-0-33/v9')
 p=folder/'Y9.csv';shutil.copyfile(a/'submission.csv',p)
 b=pd.read_csv(a/'report_per_annotator.csv')
 pq=2*b.matched_iou_sum.sum()/(2*b.tp.sum()+b.fp.sum()+b.fn.sum())
 assert len(b)==122 and abs(pq-.4425696554629769)<1e-12
 info=dict(id='Y9',test_images=180,**audit(p),source=str(a),pooled_pq=pq,report_views=len(b))
 print(info,flush=True)
 (folder/'Y9.json').write_text(json.dumps(info,indent=2))
def params(t,a=0,m=0):return dict(threshold=t,min_area=a,merge=m)
def select(code):
 ck=None;root=B
 if code=='C':return B,None,{'C':{}}
 if code=='U':
  ck=B/'checkpoints/best.pt';cases={'U':params(.5),'UC':params(.7,350)}
 elif code in ('TP','TL','TR','TM'):
  name=dict(TP='precision_loss',TL='low_lr',TR='regularized',TM='medium_lr')[code]
  ck=T/'trials'/name/'best.pt';cases={code:params(.5)}
  if code=='TP':cases['TC']=params(.55,350)
 elif code in ('A1','A2','A3','A3a'):
  root=M;ck=W/'width_1/checkpoints'/('stage'+code[1:]+'_best_calibrated.pt')
  x=torch.load(ck,map_location='cpu',weights_only=True);cases={code:params(x['calibrated_threshold'],x['min_area'])}
 elif code in ('W4','W8'):
  root=M;w=int(code[1]);ck=weights[w]
  with (filt/f'tuning_{w}ch.pkl').open('rb') as f:x=pickle.load(f)
  cases={code+'P':{k:int(x['post'][k]) if k!='threshold' else x['post'][k] for k in ('threshold','merge','min_area')},code+'G':params(.3,20,20)}
 else:raise ValueError(code)
 return root,ck,cases
def run(code,d):
 root,ck,cases=select(code)
 if all((folder/(k+'.json')).exists() and json.loads((folder/(k+'.json')).read_text())['sha256']==sha(folder/(k+'.csv')) for k in cases):
  print('Already validated, reuse',code,flush=True);return
 info={'preprocessing':root.name,'checkpoint':str(ck or ''),'checkpoint_sha256':sha(ck) if ck else ''}
 if ck:
  state=torch.load(ck,map_location='cpu',weights_only=True)
  model=up.build_unet(int(state['base_channels']),bool(state.get('signed_head',False)))
  model.load_state_dict(state['model']);model=model.eval().cuda()
  info.update(width=int(state['base_channels']),signed_head=bool(state.get('signed_head',False)),epoch=state.get('epoch'),parameters=sum(x.numel() for x in model.parameters()))
  if code=='TP':
   final=torch.load(T/'best_tuned.pt',map_location='cpu',weights_only=True)
   assert all(torch.equal(t,final['model'][k]) for k,t in state['model'].items())
  if root==M:model=model.to(memory_format=torch.channels_last)
 pred={k:[] for k in cases};scores={k:[] for k in cases}
 def work(r,j,pr,test):
  stem=P(r['name']).stem
  truth=None if test else d.truth(r)
  for key,settings in cases.items():
   if code=='C':
    n,lab=cv2.connectedComponents(pr.astype(np.uint8),connectivity=8);n-=1
   else:lab,n=up.predict_instances(d,r,pr,**settings)
   if test:pred[key].append((j,encode(stem,lab)))
   else:
    for row in up.score_labels(lab,n,truth):scores[key].append(dict(image=r['name'],**row))
  return True
 for test,rows in ((False,val),(True,recs)):
  src=temp/root.name if test else root
  pics=data(src)
  bs=4 if root==M else 1
  pending=collections.deque()
  with torch.inference_mode(),cf.ThreadPoolExecutor(3) as pool:
   for j in range(0,len(rows),bs):
    rr=rows[j:j+bs]
    if not ck:probs=[pics.candidate(rr[0])]
    else:
     x=torch.from_numpy(np.stack([pics.image(r) for r in rr])[:,None]).cuda().float().div_(255)
     if root==M:x=x.contiguous(memory_format=torch.channels_last)
     with torch.autocast('cuda',dtype=torch.float16):
      z=model(x)
      if code!='U':pr=z.sigmoid()
     if code=='U':pr=z.sigmoid()
     probs=pr.float()[:,0].cpu().numpy()
     assert np.isfinite(probs).all()
     if code in ['W4','W8']:probs=np.rint(probs*65535).astype('uint16').astype('float32')/65535
    for k,(r,prob) in enumerate(zip(rr,probs)):
     pending.append(pool.submit(work,r,j+k,prob,test))
     if len(pending)>=6:pending.popleft().result()
   for f in pending:f.result()
  print(code,'test' if test else 'validation',len(rows),'images',flush=True)
 for key,cfg in cases.items():save(key,sorted(scores[key],key=lambda x:(x['image'],x['annotator'])),[b for j,b in sorted(pred[key])],dict(**info,settings=cfg))
if __name__=='__main__':
 d=setup()
 for code in sys.argv[1:]:
  print('begin',code,time.ctime(),flush=True)
  if code=='Y9':y9()
  else:run(code,d)

