"""Select matched comparison windows from actual graph and reconnection predictions."""
from pathlib import Path as P
import numpy as np,json,cv2,pandas as pd,sys,hashlib,csv,ijson,collections
from pycocotools import mask as coco
from PIL import Image
a=P('research_final');out=a/'local_evaluation';raw=P('MAGFilo_1.0_Kaggle_2026')
atlas=a/'figures/atlas';d=a/'research_data'
names={'E4':'E4_affinity','E4CC':'E4_connected_component_control','E5':'E5_reconnection','E6':'E6_candidate_scoring'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def label(stem,code):
 with np.load(out/'structure/postprocessing'/names[code]/(stem+'.npz')) as z:return z['labels']
def get(view):
 stem=view.split('-')[1];p=raw/'train/train_images'/(stem+'.jpeg')
 return cv2.imread(str(p),0),p,stem
def truths():
 gt=collections.defaultdict(list)
 with next(raw.glob('train/*.json')).open('rb') as f:
  for ann in ijson.items(f,'annotations.item',use_float=True):
   if ann['image_id'] in keep:gt[ann['image_id']].append(coco.merge(coco.frPyObjects(ann['segmentation'],2048,2048)))
 return gt
def diff(u,v):
 data=[]
 for k in (u,v):
  path=out/'structure/tables'/(names[k]+'_per_annotator.csv')
  t=pd.read_csv(path);data.append(t[t.partition=='evaluation'].set_index('annotator').pq)
 return (data[1]-data[0]).sort_values(ascending=False)
def overlap(g,r):
 aa=np.bincount(r.ravel())[1:]
 cross=np.bincount(r[g>0],minlength=len(aa)+1)[1:]
 return cross/(g.sum()+aa-cross)
def measure(view,u,v):
 img,p,stem=get(view)
 left=label(stem,u);right=label(stem,v)
 for i,enc in enumerate(gt[view]):
  g=coco.decode(enc)
  lu,ru=overlap(g,left),overlap(g,right)
  yield dict(view=view,obj=i,box=[int(z) for z in coco.toBbox(enc)],left=u,right=v,a=lu.max(initial=0.),b=ru.max(initial=0.),change=ru.max(initial=0.)-lu.max(initial=0.))
def make(n,v):
 im,p,stem=get(v['view']);x,y,w,h=v['box'];l=max(150,round(1.55*max(w,h)));x=max(0,min(2048-l,round(x+(w-l)/2)));y=max(0,min(2048-l,round(y+(h-l)/2)))
 if n==33:x,y,l=786,1370,265
 region=np.s_[y:y+l,x:x+l]
 full=atlas/(stem+'.png')
 if not full.exists():Image.fromarray(im).save(full)
 assert np.array_equal(cv2.imread(str(full),0),im)
 mask=coco.decode(coco.merge(gt[v['view']]))[region]>0
 bg=im[region]
 panels=[]
 for mode in ('gt',v['left'],v['right']):
  rgb=np.repeat((bg*.69)[...,None],3,axis=2)
  if mode=='gt':groups=[(mask,(0,216,255))]
  else:
   r=label(stem,mode)[region]>0
   groups=[(r&mask,(0,239,155)),(r&~mask,(255,83,37)),(mask&~r,(31,123,255))]
  if n==33:
   if mode=='gt':ids=[coco.decode(k)[region]>0 for k in gt[v['view']]]
   else:
    labels=label(stem,mode)[region]
    ids=[labels==i for i in np.unique(labels) if i]
   ids=sorted((q for q in ids if q.any()),key=lambda q:np.nonzero(q)[1].mean())
   palette=[(13,232,226),(249,94,196),(255,210,42),(178,126,255),(255,162,84)]
   groups=[(q,palette[i%5]) for i,q in enumerate(ids)]
   print('region',mode,[int(q.sum()) for q in ids])
  for q,c in groups:rgb[q]=rgb[q]*.08+np.array(c)*.92
  name=f'{n}_1_{mode}';path=atlas/(name+'.png')
  Image.fromarray(rgb.round().astype('uint8')).save(path)
  panels.append(dict(panel=mode,key=name,sha256=sha(path),width=l))
 return dict(slide=n,index=1,image=stem,view=v['view'],additional_view='',source=p.as_posix(),source_sha256=sha(p),raw=stem,x=x,y=y,side=l,panels=panels)
if __name__=='__main__':
 pairs=[('E4CC','E4'),('E4','E5'),('E5','E6')]
 keep=set(x for u,v in pairs for x in diff(u,v).sort_values(ascending=(v=="E6")).head(10).index)
 gt=truths();chosen=[];records=[]
 for n,(u,v) in enumerate(pairs,33):
  rows=[r for obs in diff(u,v).sort_values(ascending=(v=="E6")).head(10).index for r in measure(obs,u,v)]
  records.extend(rows)
  if n==35:obj=min((r for r in rows if max(r["box"][2:])<=435 and r["a"]>.5 and r["b"]==0),key=lambda r:r["change"])
  else:obj=max((r for r in rows if max(r['box'][2:])<=435 and r['a']<=.5 and r['b']>.5),key=lambda r:r['change'])
  print(n,obj,flush=True);chosen.append((n,obj))
 pd.DataFrame(records).to_csv(out/'object_screen.csv',index=False)
 if 'publish' in sys.argv:
  (out/'objects.json').write_text(json.dumps(chosen,indent=2))
  frames=[v for v in json.loads((d/'roi_panels.json').read_text()) if v['slide']<=30]
  frames.extend(make(n,v) for n,v in chosen)
  (d/'roi_panels.json').write_text(json.dumps(frames,indent=1))
  pd.DataFrame([dict(**{k:v for k,v in f.items() if k!='panels'},panels=' '.join(p['panel'] for p in f['panels'])) for f in frames]).to_csv(d/'roi_panels.csv',index=False)

