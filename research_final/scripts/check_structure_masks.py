"""Independent per-instance comparison of every validation raster in the structure study."""
from rescore import *
a=P('research_final/local_evaluation')
def check():
 arms=dict(E1='E1_mask',E2='E2_spine',E3='E3_connectivity',E4CC='E4_connected_component_control',E4='E4_affinity',E5='E5_reconnection',E6='E6_candidate_scoring')
 tabs={k:pd.read_csv(a/f'{k}_validation.csv').set_index('annotator') for k in arms}
 images=tabs['E6'].groupby('image')
 gt=collections.defaultdict(list)
 valid=set(tabs['E6'].index)
 for key,r in gtstream():
  if key in valid:gt[key].append(r)
 assert len(gt)==249
 rows=[]
 for j,(name,obs) in enumerate(images):
  gold={k:[np.flatnonzero(coco.decode(r).ravel()) for r in gt[k]] for k in obs.index}
  for code,arm in arms.items():
   folder=F/'structure_controlled_full' if code in ('E1','E2','E3') else a/'structure'
   with np.load(folder/'postprocessing'/arm/(P(name).stem+'.npz')) as z:lab=z['labels'].ravel()
   assert lab.size==2048**2
   size=np.bincount(lab)[1:];total=size.sum()
   if code=='E5':original=lab;orig_size=size
   if code=='E6':
    ix=np.flatnonzero(lab);ids=lab[ix]
    before=original[ix];assert (before>0).all()
    if len(ix):
     unique,idx=np.unique(ids,return_index=True);m=before[idx]
     assert (before==m[ids-1]).all() and len(np.unique(m))==len(size) and np.array_equal(orig_size[m-1],size)
   for view,segments in gold.items():
    idx=np.unique(np.concatenate(segments));cross=(lab[idx]>0).sum()
    mat=[]
    for seg in segments:
     hit=np.bincount(lab[seg],minlength=len(size)+1)[1:]
     mat.append(hit/(len(seg)+size-hit))
    mat=np.asarray(mat)
    pairs=linear_sum_assignment(-np.where(mat>.5,mat+max(mat.shape)+1,0))
    iou=mat[pairs];matches=iou[iou>.5];tp=len(matches)
    vals=[2*matches.sum()/(len(segments)+len(size)),2*cross/(len(idx)+total),tp,len(size)-tp,len(segments)-tp]
    keys='pq pixel_dice instance_tp instance_fp instance_fn'.split()
    np.testing.assert_allclose(vals,tabs[code].loc[view,keys].to_numpy(float),atol=1e-12,rtol=0)
    rows.append([code,name,view,*vals])
  if (j+1)%25==0:print(j+1,flush=True)
 assert len(rows)==249*7
 pd.DataFrame(rows,columns=['code','image','annotator',*keys]).to_csv(a/'structure_recalculation.csv',index=False)
 print('Verified',len(rows),'view scores and 145 E6 subset checks')
if __name__=='__main__':check()

