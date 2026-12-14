"""Independent mask-level audit. Read one image at a time, ground truth encoded in COCO RLE."""
from pathlib import Path as P
import numpy as np,pandas as pd,cv2,ijson,hashlib,json,collections,sys
from scipy.optimize import linear_sum_assignment
from pycocotools import mask as coco
from PIL import Image
D=P('research_final/research_data');F=P('Final/processed_images')
B=F/'normalized_unet_full';M=F/'normalized_unet_multiview_full';W=F/'normalized_unet_width_ablation';G=P('MAGFilo_1.0_Kaggle_2026');ann=next(G.glob('train/*.json'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gtstream():
 with ann.open('rb') as f:
  for a in ijson.items(f,'annotations.item',use_float=True):
   yield a['image_id'],coco.merge(coco.frPyObjects(a['segmentation'],2048,2048))
def check():
 inv=pd.read_csv(B/'tables/inventory.csv')
 pd.testing.assert_frame_equal(inv,pd.read_csv(M/'tables/inventory.csv'))
 train={p.name for p in G.glob('train/**/*.jpeg')};test={p.name for p in G.glob('test/**/*.jpeg')}
 with ann.open('rb') as f:views={a['id']:a['file_name'] for a in ijson.items(f,'images.item')}
 assert set(inv.image)==train==set(views.values()) and not test&train
 for p in G.rglob('*.jpeg'):
  with Image.open(p) as im:assert im.size==(2048,2048)
 assert sha(ann)==json.loads((B/'experiment.json').read_text())['annotation_sha256']
 for model in [B,M]:
  assert sha(model/'checkpoints/best.pt')==json.loads((model/'training_complete.json').read_text())['checkpoint_sha256']
 tuned=F/'normalized_unet_tuned_full'
 assert sha(tuned/'best_tuned.pt')==json.loads((tuned/'result.json').read_text())['checkpoint_sha256']
 def dates(xs):return {x[:8] for x in xs}
 assert not dates(inv.image[inv.split=='train'])&dates(inv.image[inv.split=='val'])
 gt=collections.defaultdict(list);areas=[]
 for key,rle in gtstream():gt[key].append(rle);areas.append(int(coco.area(rle)))
 meta=dict(train=len(train),test=len(test),overlap_days=len(dates(train)&dates(test)),views=len(views),instances=len(areas),median_area=np.median(areas),annotation_sha256=sha(ann),val_days=len(dates(inv.image[inv.split=='val'])),train_days=len(dates(inv.image[inv.split=='train'])))
 print(meta,flush=True)
 (D/'dataset.json').write_text(json.dumps(meta,indent=2))
 rows=[];cv2.setNumThreads(2)
 for j,name in enumerate(inv[inv.split=='val'].image):
  stem=name[:-5];targets={v:gt[v] for v,n in views.items() if n==name}
  masks=[('C',B/'prepared/candidates'/f'{stem}.png'),('U',B/'predictions'/f'{stem}_unet.png'),('M',M/'predictions'/f'{stem}_unet.png')]
  for method,p in masks:
   if method!='C':assert sha(p)==json.loads(p.with_name(stem+'.json').read_text())['mask_sha256']
   pred=cv2.imread(str(p),0);assert pred.shape==(2048,2048)
   count,cc=cv2.connectedComponents((pred>0).astype('uint8'),connectivity=8)
   size=np.bincount(cc.ravel(),minlength=count);pa=size[1:];total=pa.sum()
   for a,m in targets.items():
    idx=np.flatnonzero(coco.decode(coco.merge(m)).ravel());over=np.count_nonzero(cc.ravel()[idx]);dice=2*over/(total+len(idx)) if total+len(idx) else 0
    mat=np.zeros((len(m),count-1))
    for t,r in enumerate(m):
     l,b,w,h=map(int,coco.toBbox(r));cut=coco.decode(r)[b:b+h,l:l+w].astype(bool);hit=np.bincount(cc[b:b+h,l:l+w][cut],minlength=count)[1:]
     mat[t]=hit/(int(coco.area(r))+pa-hit)
    ids=linear_sum_assignment(-np.where(mat>.5,mat+max(mat.shape)+1,0))
    matches=mat[ids];matches=matches[matches>.5];tp=len(matches)
    pq=2*matches.sum()/(len(m)+count-1) if len(m)+count>1 else 0
    rows.append([name,a,method,pq,dice,tp,count-1-tp,len(m)-tp,matches.sum(),over,total-over,len(idx)-over])
  if j%25==0:print('rescored',j+1,flush=True)
 df=pd.DataFrame(rows,columns='image annotator code pq pixel_dice instance_tp instance_fp instance_fn sum_matched_iou pixel_tp pixel_fp pixel_fn'.split())
 df.to_csv(D/'mask_recalculation.csv',index=False)
 for code,base,method in [('C',B,'Candidates after all conditions'),('U',B,'U-Net output'),('M',M,'U-Net output')]:
  old=pd.read_csv(base/'tables/metrics_per_annotator.csv')
  old=old[(old.split=='val')&(old.method==method)].set_index(['image','annotator']).sort_index()
  new=df[df.code==code].drop(columns='code').set_index(['image','annotator']).sort_index()
  print(code,len(new),new.groupby(level=0).mean().mean().to_dict(),flush=True)
  pd.testing.assert_index_equal(old.index,new.index)
  np.testing.assert_allclose(old[new.columns],new,atol=1e-12,rtol=0)
 print('all predictions agree')
if __name__=='__main__':check()
