"""Single analytical registry. Append evidence-level rows, never infer execution from code."""
from stats import *
import re,gzip,datetime,csv
K=A/'outputs/solar-filament-0-33';L=P('research/filament_competition_2026-11-03/latest_run')
subsdf=pd.read_csv(D/'submission_audit.csv',keep_default_na=False).set_index('ref')
items=[];used=set()
core='Core research';support='Supporting experiment';bad='Meaningful failure';pre='Preliminary experiment';un='Unverified experiment';dup='Redundant experiment';other='Unrelated experiment'
def make(id,date,model,aim,idea,path,*,parent='',category=core,scope='Final · 562 train / 145 validation by date',method='Image mean of annotator means · 1:1 IoU > 0.5',config='',prep='2048² normalized',hw='CUDA',status='completed',note='Repeated validation and selection',show=True,training='',pq='',dice='',tp='',fp='',fn='',sub=None,commit='',version='',stage='analysis',source='',data='MAGFiLO 1.0 Kaggle 2026'):
 pub=prv=''
 if sub:
  used.add(int(sub));a=subsdf.loc[int(sub)];pub=a.publicScore;prv=a.privateScore
 items.append(dict(id=id,date=date,stage=stage,category=category,in_main=show,status=status,depends_on=parent,objective=aim,hypothesis_or_question=idea,architecture=model,dataset=data,split=scope,preprocessing=prep,hyperparameters=config,training=training,hardware=hw,evaluation=method,pq=pq,dice=dice,tp=tp,fp=fp,fn=fn,submission=sub or '',public=pub,private=prv,limitation=note,commit=commit,notebook=version,evidence=str(path).replace('\\','/'),cross_reference=source))
def scores(a):return dict(pq=a.pq,dice=a.pixel_dice)
def official(h):
 refs=subsdf[subsdf.sha256==h].index
 return min(refs) if len(refs) else None
def local():
 make('EARLY','2026-09-30','U-Net baseline','Establish submission floor','Can pixel masks yield valid instances?',A/'submissions.csv',scope='Kaggle test',method='Kaggle',config='scriptVersionId 354197171',prep='see source history',hw='Kaggle',sub=56714865,note='Script ID only',version='solar-filament-2026-baseline-model-u-net',category=support)
 make('DETECT','2026-10-01','YOLO26 baseline','Compare proposal route','Can a detector give valid instances?',A/'submissions.csv',scope='Kaggle test',method='Kaggle',config='scriptVersionId 354368137',prep='see source history',hw='Kaggle',sub=56749007,note='Script ID only',version='solar-filament-yolo26-baseline',category=support)
 make('NATIVE','2026-10-03','YOLO26 full resolution','Native detail','Can full resolution recover fine structures?',A/'submissions.csv',scope='Kaggle test',method='Kaggle',config='scriptVersionId 354882192',prep='full resolution',hw='Kaggle',sub=56801797,note='No isolation of resolution effect',version='solar-filament-yolo26-full-res-0-36',category=support,parent='DETECT')
 make('POLY','2026-10-07','YOLO26 polygon','Avoid mask overlap','Can polygons preserve instance identity?',A/'submissions.csv',scope='Kaggle test',method='Kaggle',config='scriptVersionId 355957566',prep='exclusive polygons',hw='Kaggle',sub=56908175,note='No matched local score',version='sola-filament-yolo26-plygon',parent='NATIVE',category=support)
 make('TILES','2026-10-15','Tiled U-Net','Densely segment dark filaments','Does a soft proxy enable threshold selection?',A/'outputs/solar-filament-u-net/v9/log.json.gz',scope='tiled training',method='proxy selection; never substitute for PQ',config='cutoff 0.70; harmonic objective 0.3816',prep='tiles',hw='Kaggle',note='Tile metrics incompatible',version='solar-filament-u-net v9',category=support)
 make('CUSTOM','2026-10-30','custom U-Net','Instance-sensitive training','Can object-aware supervision help?',A/'submissions.csv',scope='Kaggle test',method='Kaggle',config='scriptVersionId 363397731',prep='see source history',hw='Kaggle',sub=57788231,note='No inference from synthetic throughput',version='solar-filament-unet-pq',category=support)
 make('OVERLAP','2026-11-02','Submitted masks','Validate disjointness','Do errors coincide with pixel conflicts?',D/'submission_audit.csv',category=bad,scope='32 files',method='COCO sum areas minus union area',config='5/32 rejected; all five have overlaps',prep='RLE',hw='CPU',status='rejected',note='Formatting failure, no numerical score')
 yfiles=[]
 for v,ep in [(7,28),(8,10),(9,20),(10,41),(12,29)]:
  p=K/f'v{v}' if v!=10 else L
  m=pd.read_csv(p/'report_per_annotator.csv');r=pd.read_csv(p/'report_metrics.csv').iloc[0]
  yfiles.append(set(m.image_id));assert len(m)==122 and m.file_name.nunique()==72
  assert abs(r.PQ-m.matched_iou_sum.sum()/(m.tp.sum()+.5*(m.fp+m.fn).sum()))<1e-10
  s=read(p/'selected_pipeline.json');a=read(p/'submission_audit.json')
  make(f'Y{v}',datetime.datetime.strptime(read(K/f'v{v}'/'receipt.json')['created_utc'],'%I:%M %p, %A %d %B %Y UTC').date().isoformat(),'YOLO26s' if v<10 else 'YOLO11s-seg','Recover masks from probability maps','How sensitive is report PQ to the chosen pipeline?',p/'report_per_annotator.csv',scope='72 report / 122 records',parent='NATIVE',method='pooled report PQ',config=str(s['postprocessing']),training=f'{ep} epochs',prep=s['checkpoint'].split('/')[3],hw='Kaggle GPU',pq=r.PQ,tp=r.TP,fp=r.FP,fn=r.FN,sub=official(a.get('sha256')),version=f'solar-filament-0-33 v{v}',note='Multiple changes; score linked by SHA256 only',source=str(p/'submission_audit.json'))
 assert all(x==yfiles[0] for x in yfiles)
 hb=dict(scope='532 train / 82 calibration / 93 report',method='pooled report PQ, strict IoU > 0.5',prep='native probability maps',hw='Kaggle GPU',note='Repeated report inspection')
 make('NAN','2026-11-04','PQ50 hybrid','Stabilize training','Did training fail before refit?',P('Best/repair_2026_11_04/REPAIR_REPORT.md'),category=bad,status='completed with nonfinite loss',config='NaN from epoch 3 in first ResNet34',pq=.003451,tp=3,fp=17,fn=1076,**hb)
 both=read(J/'v3_paired_report_comparison.json')
 for i,k in enumerate(['old','new']):
  b=both[k];e=H/'latest_run_evidence.json' if not i else J/'pilot_full_run_evidence.json'
  audit=read(next((H/'latest_kaggle_output').glob('*/submission_audit.json'))) if not i else read(J/'submission_identity_audit.json')[2]
  make('H3' if i else 'H2','2026-11-09' if i else '2026-11-07','ResNet34 + EfficientNetV2-S','Local and competition transfer','Does a revised training procedure transfer?',J/'v3_paired_report_comparison.json',parent='H2' if i else 'NAN',config='instance-balanced v3' if i else 'finite FP32 repair',training=f'{60 if i else 32} epochs per network',pq=b['PQ'],tp=b['TP'],fp=b['FP'],fn=b['FN'],sub=official(audit['sha256']),version='filament-v3-warm-start-pilot' if i else 'solar-filament-notebook',source=e.as_posix(),**hb)
 for id,folder in [('REPLAY','saved_prediction_benchmark'),('TREE','component_tree_benchmark')]:
  path=H/folder/'report_by_image.json';a=pd.read_json(path);assert len(a)==93
  make(id,'2026-11-08',folder,'Reuse H2 predictions','Can new component selection help?',path,parent='H2',category=support,config='saved maps only',pq=a.sum_IoU.sum()/(a.TP.sum()+.5*(a.FP+a.FN).sum()),tp=a.TP.sum(),fp=a.FP.sum(),fn=a.FN.sum(),**hb)
 path=next(J.glob('sam_full_output/*/selected_refinement.json'));a=read(path)
 make('SAM','2026-11-09','SAM crop fusion','Refine candidates','Does crop fusion clear the adoption margin?',path,category=bad,status='completed, rejected',scope='82 calibration only',method='pooled calibration PQ',prep='crop fusion',hw='Kaggle GPU',config='gain gate 0.01; prior %.6f'%a['prior_calibration_PQ'],pq=a['refiner_best']['PQ'],parent='H3',note='Prior retained; 58150712 matches 58147464 byte for byte')
 box=A/'outputs/filament-box-crop-v5/v1'
 b=read(box/'selected_refinement.json')
 assert b['recipe']['family']=='prior' and read(box/'submission_audits.json')['selected']['sha256']==subsdf.loc[58147464].sha256
 assert read(box/'refiner_report.json')['selected']==read(box/'refiner_report.json')['baseline']
 make('BOX','2026-11-09','Box-crop v5','Refine instances','Can box crops clear a +0.01 adoption margin?',box/'selected_refinement.json',category=support,status='completed, below adoption margin',scope='82 calibration only',method='pooled calibration PQ',prep='512² crops',hw='dual GPU',config='min area 40, threshold 0.35, cutoff 0.3, variant m1',training='30 and 47 epochs',pq=b['refiner_best']['PQ'],parent='H3',version='filament-box-crop-v5 v1',note='Prior retained. Report and CSV correspond to H3.',source=(box/'refiner_report.json').as_posix())
 make('TPU','2026-11-09','TPU','Feasibility','Is this backend viable?',A/'sessions.csv',category=un,status='both versions cancelled',scope='pilot',method='execution only',prep='backend test',hw='Kaggle',parent='H3',note='No accuracy result',show=False)
 for i,a in pd.read_csv(F/'solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv').iterrows():
  make('P%02d'%i,'2026-11-23',a.stage,'Develop candidate pipeline','Will this step improve foreground recovery?',F/'solar_preprocessed/preview/experiment_journey/aggregate_metrics.csv',category=pre,scope='6 preview images',method='pooled pixels',prep=a.label,hw='local',dice=a.dice,config=a.role,parent=a.parent,note='Small training preview',show=i in (0,5,6,7,8,9,10))
 for base,code in [(B,'C'),(B,'U'),(M,'M')]:
  s=pd.read_csv(base/'tables/summary.csv');s=s[s.method.str.startswith('Candidates' if code=='C' else 'U-Net')]
  a=s[s.split=='val'].iloc[0];tr=s[s.split=='train'].iloc[0];cfg=read(base/'training_settings.json')
  make(code,'2026-11-28' if code=='M' else '2026-11-26','classical' if code=='C' else 'ThreeLevelUNet w8','Recover foreground','Does segmentation improve instance matching?',base/'tables/metrics_per_annotator.csv',parent={'C':'P06','U':'C','M':'TC'}[code],hw='CPU' if code=='C' else 'CUDA AMP',config='209–35251 px, span ≤850, radius exclusion' if code=='C' else json.dumps({k:v for k,v in cfg.items() if k not in ('python','initial_checkpoint')}),training=f'train PQ {tr.pq:.7f} Dice {tr.pixel_dice:.7f}'+('' if code=='C' else ' epoch 9/13'),prep='original / CLAHE / normalized as separate inputs' if code=='M' else 'normalized full 2048²',source='research_data/mask_recalculation.csv',**scores(a))
 tune=F/'normalized_unet_tuned_full'
 for _,a in pd.read_csv(tune/'raw_leaderboard.csv').iterrows():
  if a['name']=='baseline':continue
  make('T_'+a['name'],'2026-11-28','ThreeLevelUNet w8','Separate weight changes','Does fine-tuning alone help?',tune/'raw_leaderboard.csv',parent='U',config=f'lr={a.learning_rate}, wd={a.weight_decay}, w+={a.positive_weight}, Dice={a.dice_weight}, accumulation={a.accumulation}, threshold=.5',training=f'epoch {a.epoch}; loss {a.train_loss}',category=support,**scores(a))
 for id,j in [('UC',2),('TC',3)]:
  a=pd.read_csv(tune/'comparison.csv').iloc[j];make(id,'2026-11-28','ThreeLevelUNet w8','Separate threshold changes','How much can cleanup explain?',tune/'comparison.csv',parent='U' if j==2 else 'T_precision_loss',config=f'cutoff {a.threshold}; minimum area {a.min_area}',**scores(a))
 path=F/'structure_controlled_full/tables'
 for i in (1,2,3):
  f=next(path.glob(f'E{i}*per_image.csv'));t=pd.read_csv(f);a=t[t.partition=='evaluation'].mean(numeric_only=True)
  make('E'+str(i),'2026-11-30',f.stem.split('_')[1],'Test structural supervision','Do thin structures benefit?',f,parent='E'+str(i-1) if i>1 else 'U',scope='447 fit / 115 calibration / 145 evaluation',config='threshold .47; spine weight %.1f, topology %.1f'%(.3 if i>1 else 0,.2 if i==3 else 0),training='5 epochs',category=bad if i==3 else core,**scores(a))
 for i,n in enumerate(['affinity','reconnection','candidate scoring'],4):
  make('E'+str(i),'2026-11-30',n,'Recover separated fragments','Can an affinity graph reconnect components?',path.parent/'progress.log',scope='447 / 115 / 145',category=un,parent='E'+str(i-1),status='epoch 4/5 step 200/447' if i==4 else 'implemented, full evaluation absent',show=False,note='Full-scale result missing')
 for i,a in pd.read_csv(W/'postprocess_filter/validation_summary.csv').iterrows():
  w=a.model[0];j=i%3;id='W'+w+'RPF'[j];cfg=[('.60, 350','.40, 350, 20, –','.30, 20, 20, .26'),('.55, 350','.30, 600, 20, –','.30, 20, 20, .24')][w=='8'][j]
  make(id,'2026-12-08' if not j else '2026-12-09','ThreeLevelUNet w'+w+' '+a.step,'Control false positives','Can component features discriminate true matches?',W/'postprocess_filter/validation_per_annotator.csv',parent='W'+w+'R' if j else ('M' if w=='8' else 'U'),config='threshold, min area px, merge px, keep = '+cfg,training=('96/100; 30777 params' if w=='4' else '9/13; 122321 params')+f"; train PQ {a['training PQ']:.6f}",prep='one input channel; multiple training representations',note='Different training budgets, targets, cutoffs. W8R=M. Only classifier OOF.',tp=a.instance_tp,fp=a.instance_fp,fn=a.instance_fn,source='Final/solar-filament-unet-postprocess-filter.ipynb',**scores(a))
if __name__=='__main__':local();print(len(items));pd.DataFrame(items).to_csv(D/'experiment_registry.csv',index=False,encoding='utf-8-sig')
