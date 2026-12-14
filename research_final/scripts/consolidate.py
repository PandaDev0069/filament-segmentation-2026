"""Link analytical rows, runs, notebooks, and immutable submissions. Does not contact Kaggle."""
from registry import *
from collections import Counter
import gzip,ijson
def table(path):return pd.read_csv(path,dtype=str,keep_default_na=False)
def output(df,path):df.to_csv(path,index=False,encoding='utf-8-sig')
def tidy():
 a=table(A/'download_manifest.csv')
 r=a.identifier.str.contains('rsna-knee-101')
 a.loc[r,['destination','status','sha256','relevance_or_skip_reason']]=['','screened','','Unrelated knee data, false text match. Discarded recovery copy.']
 a=a.drop_duplicates()
 v=table(A/'versions.csv');v=v[~v.ref.str.contains('rsna-knee')].copy()
 screen=table(A/'account_screen.csv');screen.loc[screen.ref.str.contains('rsna-knee'),'related']='False'
 output(screen,A/'account_screen.csv')
 output(v,A/'versions.csv')
 for f,why in [('account_screen.csv','83 owned entries and evaluator, source screening'),('competition_index.csv','public discovery metadata'),('submissions.csv','official pre-deadline scores'),('sessions.csv','session status and output metadata'),('versions.csv','sources and runtime metadata')]:
  a=a[a.original_path!=f].reset_index(drop=True)
  a.loc[len(a)]=[CNAME,'snapshot',f,(A/f).as_posix(),'index',str((A/f).stat().st_size),why,sha(A/f)]
 a=a.reset_index(drop=True)
 output(a,A/'download_manifest.csv')
 return a,v
CNAME='filament-segmentation-2026'
def static():
 local()
 def get(id):return next(b for b in items if b['id']==id)
 k=A/'outputs'
 f=k/'solar-filament-unet-pq/v7/results_summary.json';a=read(f);sc=a['validation']
 assert abs(sc['pq']-sc['iou_sum']/(sc['tp']+.5*(sc['fp']+sc['fn'])))<1e-12
 get('CUSTOM').update(pq=sc['pq'],tp=sc['tp'],fp=sc['fp'],fn=sc['fn'],split='141 records, selection reused',evaluation='validation pooled PQ + official score',hyperparameters=str(a['postprocess']),training='50 logged epochs',notebook='solar-filament-unet-pq v7',evidence=f.as_posix(),limitation='Selection reused; submission hash matches')
 get('TILES')['limitation']='Tile metrics incompatible. One mask differs from submission 57234894.'
 path=k/'solar-filament-u-net-full-res/v1/threshold_validation.csv';a=pd.read_csv(path).iloc[0]
 make('FULL','2026-10-16','Full image U-Net','Avoid tile seams','Does full context permit component extraction?',path,scope='validation in split_manifest.json',method='selected component PQ, pixel Dice',config='threshold .60 min area 1',prep='2048²',training='58 logged epochs',hw='Kaggle GPU',parent='TILES',version='solar-filament-u-net-full-res v1',pq=a.validation_component_PQ,dice=a.validation_pixel_Dice,tp=a.TP,fp=a.FP,fn=a.FN,category=support,note='Threshold selection on validation, no submission attribution')
 for code,path,sub in [('YS','solar-filament-yolo-sam/v1/validation_summary.json',57902464),('LEARN','solar-filament-learn/v1/selected_settings.json',57893870)]:
  f=k/path;a=read(f);a=a.get('metrics',a)
  assert abs(a['pq']-a['iou_sum']/(a['tp']+.5*(a['fp']+a['fn'])))<1e-10
  make(code,'2026-11-02','YOLO + SAM','Refine masks','Can detection prompts guide separation?',f,scope='141 records' if code=='YS' else 'validation per selected_settings',method='pooled local PQ',config='see selected_postprocessing.json' if code=='YS' else str(read(f)['settings']),prep='native',hw='Kaggle GPU',category=bad,version=path.split('/v')[0]+' v1',pq=a['pq'],tp=a['tp'],fp=a['fp'],fn=a['fn'],sub=sub,status='session complete, submission ERROR',note='Overlap, leaderboard score absent')
 for v,sub in [(1,57915038),(4,57916117)]:
  path=K/'v4/report_metrics.csv';a=pd.read_csv(path).iloc[0]
  assert read(K/f'v{v}'/'submission_audit.json')['sha256']==subsdf.loc[sub].sha256
  make('Y'+str(v),'2026-11-02','YOLO26s','Check raw instances','Can detector instances be submitted directly?',path,category=bad if v==1 else dup,show=v==1,scope='122 report records',method='all qualifying pairs',config='confidence .2; instances, no clipping',prep='raw',hw='Kaggle GPU',training='5 epochs',status='session complete, submission ERROR',pq=a.PQ,tp=a.TP,fp=a.FP,fn=a.FN,version='solar-filament-0-33 v'+str(v),sub=sub,note='Overlapping instances. v1/v4 report tables identical, distinct submission files.')
 for code in ['Y7','Y8','Y9','Y10','Y12']:
  get(code)['split']='561 train / 74 calibration / 72 report, 122 report records' if code in ['Y9','Y10','Y12'] else '72 report images / 122 records'
 for j in [1,2,3]:
  p=k/f'filament-v3-warm-start-pilot/v{j}/report_metrics.json';m=read(p)
  if j<3:
   make('FAIL'+str(j),'2026-11-08','PQ50 v3 pilot','Recover interrupted report','Did the report precede termination?',p,scope='93 report',method='pooled report before failure',prep='native',hw='Kaggle GPU',category=bad,show=False,status='ERROR, partial metrics',parent='H2',version='filament-v3-warm-start-pilot v'+str(j),pq=m['PQ'],tp=m['TP'],fp=m['FP'],fn=m['FN'],note='Intermediate run failed before a verified submission')
  else:
   df=pd.read_json(p.with_name('report_by_image.json'));assert len(df)==93 and df.date.nunique()==79
   assert abs(df.sum_IoU.sum()/(df.TP.sum()+.5*(df.FP+df.FN).sum())-get('H3')['pq'])<1e-12
   get('H3')['notebook']='filament-v3-warm-start-pilot v3';get('H2')['notebook']='solar-filament-notebook v3'
 get('NAN').update(pq=read(k/'solar-filament-notebook/v1/report_metrics.json')['PQ'],notebook='solar-filament-notebook v1')
 get('U')['commit']='uncommitted';get('M')['commit']='uncommitted'
 for code in ['E1','E2','E3','E4','E5','E6','W4F','W4P','W4R','W8F','W8P','W8R','TC','UC']:get(code)['commit']='uncommitted'
 for id,day,model,category,stage,reason,f,commit in [
 ('SMOKE','2026-11-02','Native YOLO26',pre,'smoke','Short GPU checks yielded empty detections; no full score','Best/VALIDATION-native-2048.md','514b917'),
 ('SAMSMOKE','2026-11-02','YOLO-SAM',pre,'smoke','2 images, TP 0 FP 178 FN 9; pipeline check','custom-yolo-sam/outputs/solar_yolo_sam_smoke/validation_summary.json','273af16'),
 ('SPEED','2026-10-28','custom U-Net',support,'microbenchmark','Synthetic speed measurement only','custom-Unet/validation_runs/pq_speed_validation_summary.json','custom-Unet/afc3b9a'),
 ('FILTERLAB','2026-11-09','Filter Lab',pre,'implementation','GUI exploration, no independent outcome','filter_lab/README.md','7b35b73'),
 ('DDP','2026-10-19','Full image DDP',support,'implementation','Stride fixes and runtime tests only','solar_unet_full_image_runtime.py','1f72e18'),
 ('PROPOSE','', 'Nested cross-fitting',un,'proposed','Future comparison, no completed evaluation','research_final/papers/filaments_ja.md','')]:
  make(id,day,model,'Feasibility','Can the method be run reproducibly?',f,category=category,scope='supporting work',method='engineering evidence',status=stage,hw='see evidence',prep='see evidence',note=reason,show=False,commit=commit)
 for i,r in subsdf.sort_index().iterrows():
  if i in used:continue
  dupe=str(r.duplicate_of);category=dup if dupe else (bad if r.status=='ERROR' else support if r.notebook else un)
  make('S'+str(i),r.date[:10],r.notebook.split('/')[-1] or 'unattributed file','Submission audit','Was the submitted file valid?',r.path,scope='Kaggle test',method='Kaggle',sub=i,category=category,status=r.status,show=False,prep='encoded masks',hw='unknown',stage='submission',version=r.notebook+' scriptVersionId '+str(r.scriptVersionId).removesuffix('.0') if r.notebook else '',note=('Duplicate of '+dupe if dupe else 'Scored file only, no unique run attribution' if not r.notebook else 'Secondary submission, captured in complete history'))
 assert used==set(subsdf.index)
def archive(a,v):
 sessions=table(A/'sessions.csv').set_index(['ref','version']);h=table(D/'notebook_revisions.csv');n=table(D/'local_notebooks.csv')
 indexed=[];errs=[];minutes=[]
 for k,x in v.sort_values('ref').iterrows():
  ref=x.ref;ver=x.currentVersionNumber;s=ref.split('/')[-1];key=(ref,ver)
  record=sessions.loc[key] if key in sessions.index else {}
  code=x.code_sha256
  revision=h[(h.code_sha256==code)&(h.code.astype(int)>0)];localpaths=n[(n.code_sha256==code)&(n.code.astype(int)>0)]
  commits=', '.join((revision.repository+'@'+revision['commit'].str[:10]).unique())
  state=record.get('status','source only');source=P(x.path).read_text(encoding='utf-8-sig')
  if x.path.endswith('ipynb'):
   source='\n'.join(''.join(z.get('source','')) for z in json.loads(source)['cells'] if z['cell_type']=='code')
  config=' | '.join(dict.fromkeys(re.findall(r"(?im)^\s*((?:[A-Za-z_]*(?:EPOCHS|LR|IMAGE_SIZE|IMGSZ|BATCH_SIZE|SEED|CUTOFF|THRESHOLD|BASE_CHANNELS|TILE_SIZE)|MODE|MODEL_NAME|DEVICE|MIN_AREA|TRAIN_RATIO)\s*(?::\s*\w+)?\s*=\s*[\w.\"'-]+)",source)))[:500]
  log=record.get('log','');elapsed=0;ev=[];errors=[];training=[];time=''
  if log:
   with gzip.open(log) as f:
    try:
     for z in ijson.items(f,'item'):
      elapsed=max(elapsed,float(z.get('time',0)));t=str(z.get('data',''))[:1000].strip()
      t=re.sub(r'\x1b\[[0-9;]*m','',t)
      if re.search('Error:|Exception:|KeyboardInterrupt|OutOfMemory|ValueError|out of memory|nonfinite',t,re.I):errors.append(t[:250])
      if re.search(r'(?i)\b(?:best|selected|final|validation|report|calibration|val)\b.{0,40}(?:pq|iou|loss|dice)|calibration_PQ|report_PQ|epochs completed|joint score',t):ev.append(t[:270])
      if re.search(r'(?i)(epoch[ =:]+\d+|train.loss|train_loss|train PQ loss)',t):training.append(t[:230])
    except (ijson.JSONError,ValueError):errors.append('Partial or non-JSON log, consult compressed original.')
  stamp=record.get('created_utc','')
  if stamp:
   try:time=datetime.datetime.strptime(stamp,'%I:%M %p, %A %d %B %Y UTC').date().isoformat()
   except ValueError:pass
  if 'eda' in s or 'viewer' in s:family='data exploration'
  elif 'sam' in s or 'learn' in s:family='YOLO / SAM' if 'v4-' not in s else 'SAM crop refinement'
  elif 'yolo' in s or 'polygon' in s or '0-33' in s:family='YOLO detection / segmentation'
  elif 'net' in s or 'bae0' in s:family='U-Net'
  elif 'filament-v3' in s or 'filament-notebook' in s:family='hybrid PQ50'
  elif 'box-crop' in s:family='box crop refinement'
  else:family=x.title
  why='Session evidence linked to analytical row when a metric can be attributed'
  cat=support
  if not ver or s=='self-evaluation-notebook':cat=un;why='No numbered session or external reference only'
  elif state=='ERROR':cat=bad;why='Failed run; intermediate metrics preserved separately'
  elif state!='COMPLETE':cat=un;why='Cancelled or no verified execution'
  elif 'check' in s or 'validation' in s or 'eda' in s or 'viewer' in s:cat=pre;why='Pilot, visualization or infrastructure check'
  elif (v.code_sha256==code).sum()>1:cat=dup;why='Repeated source; separate executions retained, no additional independent claim'
  if errors:errs.append([ref,ver,state,' | '.join(dict.fromkeys(errors[-3:])),log])
  ident='K'+x.id+'v'+(ver or 'NA')
  path=(A/'outputs'/s/('v'+ver)/'receipt.json').as_posix() if record.get('status') else ''
  assets=a[(a.identifier==ref)&(a.version==ver)&a.status.isin(['saved','reuse'])]
  subids=[str(z) for z in subsdf[subsdf.sha256.isin(assets.sha256)].index]
  indexed.append([ident,ref,ver,state,stamp,x.lastRunTime,elapsed,log,len(assets),', '.join(subids),x.path,code,commits,' | '.join(localpaths.path),config,' | '.join(ev[-3:]),' | '.join(errors[-2:])])
  make(ident,time,family,'Trace notebook version','See analytical experiment for tested hypothesis',x.path,stage='Kaggle version',status=state,scope='see source and versioned outputs',method='session record, no score inferred',config=config,prep='see frozen source',hw=x.machineShape or 'not reported',training=' | '.join(training[-1:]),note=why,version=ref+' v'+(ver or 'unreported'),commit=commits,category=cat,show=False,source=log or path)
 pd.DataFrame(indexed,columns='id ref version state output_created_utc api_lastRunTime_untrusted log_seconds log assets hash_matched_submissions source code_sha256 matching_git matching_local parameters metric_excerpt error_excerpt'.split()).to_csv(D/'version_evidence.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(errs,columns='ref version status log_diagnostics path'.split()).to_csv(D/'log_diagnostics.csv',index=False,encoding='utf-8-sig')
 for j,r in n.iterrows():
  path=r.path;rel=path.lower();cl=other if 'rsna' in rel else bad if r.errors else pre if 'smoke' in rel or 'notebook_runs/' in rel or 'eda' in rel else un if not int(r.executed) else support
  note={other:'Knee research',bad:'Execution contains '+r.errors,pre:'Preview, smoke or EDA',un:'No executed cells',support:'Source artifact, results represented by analytical rows when attributable'}[cl]
  matching=h[h.code_sha256==r.code_sha256];commits=', '.join((matching.repository+'@'+matching['commit'].str[:10]).unique())
  mapped=v[v.code_sha256==r.code_sha256] if int(r.code) else v.iloc[:0]
  make(f'L{j+1:03}',matching.author_date.min()[:10] if len(matching) else '',P(path).stem,'Identify implementation and prior forms',r.title[:140] or 'unknown',path,stage='local notebook',category=cl,show=False,scope='see artifact',method='artifact inventory',config=r.settings,hw='unknown',prep='see code',training=f'{r.executed}/{r.code} cells with execution counts',status='error cell' if r.errors else 'partial evidence' if int(r.executed) else 'source',note=note,commit=commits,version=', '.join(mapped.ref+' v'+mapped.currentVersionNumber),data='unrelated' if cl==other else 'see artifact')
 make('L000','','None','Inventory','No recoverable content','Baseline_model.ipynb',category=un,status='zero bytes',stage='local notebook',scope='none',prep='none',method='none',hw='none',note='Empty file; distinct historical sources retained',show=False)
def late():
 folder=A/'late'
 pre={q['id']:q for f in folder.glob('preflight*.json') for q in read(f)}
 for _,a in table(folder/'scores.csv').iterrows():
  code=a.fileName[:-4];info=pre[code];path=folder/a.fileName
  assert sha(path)==info['sha256'] and info['overlap_pixels']==0
  make('LATE_'+code,'2026-12-14',code,'Test frozen pipeline after deadline','Does validation trend transfer?',path,category=support,status=a.status.split('.')[-1],stage='late verification',scope='180 test images',method='Kaggle CLI; late',config=json.dumps(info['settings']),hw='RTX 3070 Ti Laptop, AMP',training='inference only',parent=code,note='After deadline, outside final ranking',source=(folder/'scores.csv').as_posix())
  items[-1].update(submission=a.ref,public=a.publicScore,private=a.privateScore)
def finish():
 t=pd.DataFrame(items);assert t.id.is_unique
 t['date_basis']=t.stage.map({'Kaggle version':'first available output timestamp UTC; blank if unknown','local notebook':'earliest matching Git version; not execution','analysis':'recorded run, submission or analysis day','late verification':'submission JST','submission':'Kaggle UTC'})
 t['date']=t.date.replace('','unknown')
 from lineage import enrich
 t=enrich(t).sort_values(['date','stage','sort_order','id']).drop(columns='sort_order').reset_index(drop=True);t.insert(0,'order',range(1,len(t)+1))
 output(t,D/'experiment_registry.csv')
 output(t[(t.pq!='')|(t.dice!='')|(t.submission!='')][['id','date','architecture','split','evaluation','pq','dice','tp','fp','fn','submission','public','private','status','evidence']],D/'experiment_results.csv')
 excluded=t[~t.in_main]
 output(excluded[['id','stage','category','limitation','evidence']],D/'exclusions.csv')
 (D/'excluded_experiments.md').write_text('# Scope of the paper and slides\n\nIndividual source versions are catalogued separately from analytical experiments. Their inclusion here prevents counting a source copy or repeated execution as a new scientific result. A named analysis can cite the underlying artifact. The historical submission plot covers all 32 events, including rejections and repeated files, for audit purposes only. Public third-party listings were screened as context, never as team runs.\n\n|ID|Classification|Reason|Evidence|\n|---|---|---|---|\n'+''.join(f'|{r.id}|{r.category}|{r.limitation}|{r.evidence}|\n' for r in excluded.itertuples()),encoding='utf-8')
 (D/'evidence_index.md').write_text('# Evidence by analytical claim\n\nPaths start at the workspace root. The registry links sources, split, hyperparameters, metrics, execution state and exclusions. Secondary sources are listed in version_evidence.csv and git_changes.csv. Missing values mean unknown or inapplicable. They are never numerical zero by default.\n\n|ID|Role|Evidence|Secondary evidence|\n|---|---|---|---|\n'+''.join(f'|{r.id}|{r.objective}|{r.evidence}|{r.cross_reference}|\n' for r in t[t.in_main].itertuples()),encoding='utf-8')
 print(t.stage.value_counts().to_dict(),len(excluded),'excluded')
if __name__=='__main__':
 a,v=tidy();static();archive(a,v);late();finish()


