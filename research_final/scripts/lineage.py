"""Reconcile working notebook versions, settings and independent grouping units."""
from stats import *
import re
def enrich(t):
 from registry import subsdf
 t=t.set_index('id',drop=False)
 df=pd.read_csv(D/'local_notebooks.csv',dtype=str,keep_default_na=False).set_index('path')
 t['cross_reference']=t.cross_reference.map(lambda s:str(s).replace('\\','/'))
 hist=pd.read_csv(D/'notebook_revisions.csv',dtype=str,keep_default_na=False)
 for codes,slug in [('P00 P01 P02 P03 P04 P05 P06 P07 P08 P09 P10 P11','pre-processing'),('C U M','normalized-three-level-unet'),('UC TC T_low_lr T_medium_lr T_regularized T_precision_loss','normalized-three-level-unet-tuned'),('E1 E2 E3 E4 E5 E6','structure-controlled-experiments'),('W4R W4P W4F W8R W8P W8F','unet-postprocess-filter')]:
  path='Final/solar-filament-'+slug+'.ipynb';key=df.at[path,'code_sha256'];hits=hist[hist.code_sha256==key]
  for k in codes.split():
   t.at[k,'notebook']=path+' code@'+key[:12]
   t.at[k,'commit']=', '.join((hits.repository+'@'+hits['commit'].str[:10]).unique()) or 'uncommitted'
   if k in ['U','M','C']:
    t.at[k,'cross_reference']=(D/'mask_recalculation.csv').as_posix()
    ref=pd.read_csv(D/'mask_recalculation.csv');a=ref[ref.code==k]
    for m in ['tp','fp','fn']:t.at[k,m]=int(a['instance_'+m].sum())
   if k.startswith('W'):
    w4=k[1]=='4'
    t.at[k,'training']+=('; 1→2→4, annotator mean, lr .001, warmup cosine, accumulation 8' if w4 else '; initialized from tuned, lr .0001, accumulation 4')+'; positive weight 5, Dice weight .7'
    if w4:t.at[k,'notebook']+=' + width training code@'+df.at['Final/solar-filament-unet-one-channel-ablation.ipynb','code_sha256'][:12]
    if k.endswith('R'):t.at[k,'hyperparameters']+=', 0, –'
    else:t.at[k,'hyperparameters']+='; grouping radius 20'
    if k.endswith('F'):t.at[k,'hyperparameters']+='; 22 features, 5 date folds, hist gradient boosting 300 iterations, lr .05, 15 leaves'
   if k.startswith('P'):
    p=t.at[k,'depends_on'];other=t[t.architecture==p]
    t.at[k,'depends_on']=other.index[0] if len(other) else ('P06' if k=='P11' else '')
    if k=='P11':
     t.at[k,'category']='Redundant experiment';t.at[k,'limitation']='Summary row reproducing P06, no further intervention'
 for x in ['EARLY','DETECT','NATIVE','POLY']:
  t.at[x,'notebook']+=' v'+dict(EARLY='7',DETECT='4',NATIVE='2',POLY='2')[x]
  t.at[x,'cross_reference']=subsdf.loc[int(t.at[x,'submission'])].path
  if x in ('EARLY','DETECT'):t.at[x,'limitation']='Submission bytes agree, report comparability not established'
 t.at['SAM','notebook']='filament-sam-v4-crop-refinement v1'
 t.at['U','hyperparameters']+='; fixed threshold .50, no area floor'
 t.at['C','hyperparameters']+='; signed Laplacian (−8,+1), 20 bins, upper edge, closing disabled'
 t.at['C','preprocessing']='median 3, radial 128 bins, cubic, CLAHE 1/4x4, normalized full 2048²'
 t.at['NAN','cross_reference']=(A/'outputs/solar-filament-notebook/v1/report_metrics.json').as_posix()
 for model in ['H2','H3']:
  slug=t.loc[model,'notebook'].split(' ')[0];e=A/'outputs'/slug/'v3'
  f=read(e/'selected_pipeline.json')
  t.at[model,'hyperparameters']+='; '+json.dumps(f['recipe'])+'; calibration PQ '+str(f['calibration']['PQ'])
 for model in ['REPLAY','TREE']:
  t.at[model,'in_main']=False;t.at[model,'limitation']='Reused saved H2 maps after report inspection. Descriptive comparison retained in timeline only.'
 for k in ['W4F','W4R','W8F','W8R']:
  t.at['LATE_'+k,'notebook']=t.at[k,'notebook'];t.at['LATE_'+k,'commit']='uncommitted'
  t.at['LATE_'+k,'preprocessing']='frozen 2048² multiview pipeline, normalized input only'
 t['date_basis']=t.stage.map({'Kaggle version':'first available output timestamp UTC; blank if unknown','local notebook':'earliest matching Git version; not execution','analysis':'recorded run, submission or analysis day','late verification':'submission JST','submission':'Kaggle UTC'})
 rank={k:j for j,k in enumerate('EARLY DETECT NATIVE POLY TILES FULL DDP SPEED CUSTOM SMOKE SAMSMOKE LEARN YS Y1 Y4 OVERLAP Y7 Y8 Y9 Y10 NAN H2 FAIL1 FAIL2 REPLAY TREE H3 SAM BOX TPU FILTERLAB Y12 C U T_low_lr T_medium_lr T_regularized T_precision_loss UC TC M W4R W8R W4P W4F W8P W8F LATE_W4F LATE_W4R LATE_W8F LATE_W8R'.split())}
 t['sort_order']=[rank.get(i,5000+int(str(v).split(' v')[-1]) if str(v).split(' v')[-1].isdigit() and t.at[i,'stage']=='Kaggle version' else 0) for i,v in zip(t.index,t.notebook)]
 return t.reset_index(drop=True)


