"""Reproduce lecture insets, overlay pixels, exact comparison metrics and provenance from masks."""
from mine import *
from testcases import submissions,paths
root=P('research_final/figures/atlas');root.mkdir(exist_ok=True)
source='050103-20121007131134Ch'
alt='050101-20121007131134Ch'
comp='010402-20150825082034Lh'
spec=[
(3,comp,450,581,370,'raw gt'),
(4,source,1209,1290,112,'raw gt other'),
(5,source,1209,1290,112,'gt pred-W4F err-W4F'),
(6,source,594,1595,216,'err-W4F'),
(6,source,1385,1484,216,'err-W4F'),
(6,source,1209,1290,216,'err-W4F'),
(11,comp,450,581,370,'disk mask'),
(12,comp,450,581,370,'denoise corrected input'),
(13,comp,450,581,370,'lap rawmask accepted'),
(14,source,594,1595,256,'input prob'),
(16,source,594,1595,256,'prob bin ids-U'),
(18,'040302-20220104043050Uh',1232,626,110,'raw err-C err-U'),
(19,'020101-20200105073250Uh',605,1637,110,'raw err-C err-U'),
(20,'010401-20120519070814Th',763,1229,224,'raw gt err-U'),
(22,source,594,1595,256,'gt ids-W4R ids-W4F'),
(24,'010203-20141004075414Th',1737,1473,236,'raw err-W4R err-W4F'),
(25,'030401-20140401014754Uh',590,1511,238,'ids-G ids-W4R ids-W4F'),
(26,'050202-20150621161314Mh',199,1184,358,'gt err-W4R err-W4F'),
(30,'test-20111017113714Th',1492,1570,244,'sub-Y12 sub-H3 sub-W4F')]
green=(0,239,155);red=(255,83,37);blue=(31,123,255);cyan=(0,216,255);pal=[(13,232,226),(249,94,196),(255,210,42),(178,126,255),(255,162,84)]
def save(im,key):
 dest=root/(key+'.png')
 if im.dtype!=np.uint8:im=np.clip(im,0,255).round().astype('uint8')
 if dest.exists() and np.array_equal(im,np.asarray(Image.open(dest))):return key
 Image.fromarray(im).save(dest)
 return key
def overlay(bg,groups):
 rgb=np.repeat((bg*.69)[...,None],3,axis=2)
 for mask,c in groups:
  rgb[mask]=rgb[mask]*.08+np.array(c)*.92
 return rgb
def kept(path):
 d=json.loads(path.read_text());return d
def scores(view,la,code):
 g=gts()[view];box,a,s,z,io=props(g,la)
 idx=linear_sum_assignment(-np.where(io>.5,io+max(io.shape)+1,0))
 hits=io[idx];hits=hits[hits>.5];pq=2*hits.sum()/(len(a)+len(s))
 if code in ('U','C'):
  t=refbase[(refbase.annotator==view)&(refbase.code==code)]
 else:t=ref[(ref.annotator==view)&(ref.method==code)]
 assert len(t)==1 and abs(t.iloc[0].pq-pq)<1e-12
 return dict(pq=pq,tp=len(hits),fp=len(s)-len(hits),fn=len(a)-len(hits),gt_areas=a.tolist(),pred_areas=s.tolist(),intersections=z.tolist(),iou=io.tolist(),matched_iou=hits.tolist())
def preprocess(stem,im,disk):
 ns=builder.load_namespace();c=json.loads((B/'experiment.json').read_text())['filter_config']
 det,rho,m=ns['detect_solar_disk'](im,c)
 for k in ['cx','cy','radius']:assert abs(det[k]-disk[k])<.2
 med=cv2.medianBlur(im,c['median_kernel']);med[~m]=0
 rad,*_=ns['radial_correction'](med,rho,m,c)
 cor,*_=ns['polynomial_correction'](rad,m,det,c)
 p,_=ns['prepare_fixed_clahe_input'](cor,m,c['normalization_percentiles'])
 cl=ns['apply_clahe_setting'](p,m,{'clip_limit':c['clahe_clip_limit'],'tile_grid':c['clahe_grid']})
 en,_=ns['normalized_enhanced_from_clahe'](cl,m,c['post_clahe_normalization_percentiles'])
 target=cv2.imread(str(B/f'prepared/images/{stem}.png'),0)
 print('reproduced',stem,np.mean(target!=en),np.max(abs(target.astype(float)-en)),flush=True);assert np.array_equal(en,target)
 ring=cv2.cvtColor(im,cv2.COLOR_GRAY2RGB)
 cv2.circle(ring,(round(det['cx']),round(det['cy'])),round(det['radius']),(255,210,26),11,lineType=cv2.LINE_AA)
 kernel=np.array(c['signed_laplacian_variant']['effective_kernel'],np.float32)
 lap,eligible,raw,z=ns['adaptive_candidates_with_signed_kernel'](target,m,c,kernel)
 before=ns['conservative_closing'](raw,eligible,c);b=c['annotation_area_filter'];e=c['radius_edge_filter']
 after,*_=ns['combined_conditions'](before,det,b['minimum_candidate_area_px'],b['maximum_candidate_area_px'],b['maximum_candidate_bbox_span_px'],e['minimum_edge_width_px'],e['edge_width_radius_fraction'])
 assert np.array_equal(after,cv2.imread(str(B/f'prepared/candidates/{stem}.png'),0)>0)
 assert np.array_equal(raw,before)
 print('verified classical mask',z['threshold'],np.count_nonzero(raw),np.count_nonzero(after))
 return dict(disk=ring,mask=med,denoise=med,corrected=cor,input=target,lap=127.5*(lap+1),rawmask=255*raw,accepted=255*after)
if __name__=='__main__':
 refbase=pd.read_csv(D/'mask_recalculation.csv');ref=pd.read_csv(R/'validation_replay.csv')
 sub=submissions();dic={};metrics={};frames=[];seq=collections.Counter()
 for slide,v,cx,cy,n,types in spec:
  stem=v.split('-')[1];test=v.startswith('test');subdir='test' if test else 'train';p=G/f'{subdir}/{subdir}_images/{stem}.jpeg'
  im=np.asarray(Image.open(p).convert('L')).copy();assert im.shape==(2048,2048)
  y=cy-n//2;x=cx-n//2;assert min(x,y)>=0 and max(x,y)+n<=2048
  box=np.s_[y:y+n,x:x+n];bg=im[box];full=save(im,stem)
  panels=[];seq[slide]+=1
  if not test:
   d=kept(B/f'prepared/metadata/{stem}.json');assert sha(p)==d['source_sha256']
   gt=gts()[v];g=coco.decode(coco.merge(gt))[box]>0
   if v==comp and v not in dic:dic[v]=preprocess(stem,im,d['disk'])
  for s in types.split():
   a,_,code=s.partition('-');cropped=True
   if a=='raw':arr=(bg.astype(float)-96)*(255./59) if slide in [18,19] else bg
   elif a in ['disk','mask','denoise','corrected','lap','rawmask','accepted'] or a=='input' and v==comp:
    cropped=a not in ['disk','mask'];arr=dic[v][a];arr=arr[box] if cropped else arr
   elif a=='input':arr=cv2.imread(str(B/f'prepared/images/{stem}.png'),0)[box]
   elif a=='prob':
    path=B/f'predictions/{stem}_probability.png';assert sha(path)==kept(B/f'predictions/{stem}.json')['probability_sha256'];arr=255*up.read_probability(path)[box]
   elif a=='bin':arr=255*(labels(stem,'U')[box]>0)
   elif a in ['gt','other']:
    gtmask=g if a=='gt' else coco.decode(coco.merge(gts()[alt]))[box]>0
    arr=overlay(bg,[(gtmask,cyan)])
   elif a=='sub':
    arr=overlay(bg,[(coco.decode(coco.merge(sub[stem][code]))[box]>0,green)])
   else:
    if code=='G':
     ls=[coco.decode(r)[box]>0 for r in gt];ls=[m for m in ls if m.any()]
    else:
     la=labels(stem,code)
     if v+'_'+code not in metrics:metrics[v+'_'+code]=scores(v,la,code)
     target=la[box];m=target>0
     ls=[target==i for i in np.unique(target) if i]
    if a=='ids':
     ls.sort(key=lambda w:np.nonzero(w)[0].mean())
     arr=overlay(bg,[(w,pal[j%len(pal)]) for j,w in enumerate(ls)])
     print('instances',slide,s,[int(h.sum()) for h in ls])
    elif a=='pred':arr=overlay(bg,[(m,green)])
    elif a=='err':
     arr=overlay(bg,[(m&g,green),(m&~g,red),(~m&g,blue)])
     print(slide,s,'TP FP FN',*(int(h.sum()) for h in [m&g,m&~g,~m&g]))
   assert arr.shape[:2]==((n,n) if cropped else (2048,2048))
   key=save(arr,f'{slide:02d}_{seq[slide]}_{s}')
   panels.append(dict(panel=s,key=key,sha256=sha(root/(key+'.png')),width=int(arr.shape[0])))
  frames.append(dict(slide=slide,index=seq[slide],image=stem,view=v,additional_view=alt if slide==4 else '',source=p.as_posix(),source_sha256=sha(p),raw=full,x=x,y=y,side=n,panels=panels))
 (D/'roi_panels.json').write_text(json.dumps(frames,indent=1))
 (D/'roi_metrics.json').write_text(json.dumps(metrics,indent=1))
 a=pd.DataFrame([dict(**{k:v for k,v in f.items() if k!='panels'},panels=' '.join(p['panel'] for p in f['panels'])) for f in frames])
 a.to_csv(D/'roi_panels.csv',index=False)



