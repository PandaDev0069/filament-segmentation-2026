"""Evidence and selection policy for each discovered weight object, grouped by original purpose."""
from pathlib import Path as P
import csv,json
a=P('research_final/local_evaluation')
def decision(p):
 if p.endswith('.bin'):return 'fixture','binary test data, no trained segmentation weights'
 if p in ['yolo11n.pt','weights/sam_vit_b_01ec64.pt','custom-yolo-sam/sam2.1_t.pt','custom-yolo-sam/yolo26n.pt'] or '/pretrained/' in p or p.endswith('yolo11m.pt'):return 'initialization','generic weights without filament calibration'
 if 'smoke' in p or 'resource_cpu_checks' in p or 'validation_runs/' in p:return 'implementation test','reduced data, memory or execution check'
 if 'Best/validation/' in p or 'Best/pq50_validation/' in p:return 'smoke or throughput control','see job.json, args.yaml, smoke_submission.csv and config.json in validation directories'
 if 'Best/repair_' in p:return 'numerics control','finite-gradient or short smoke check, superseded by repaired H2'
 if 'sam_full_output' in p:return 'SAM','full calibration was below acceptance rule, exported H3'
 if 'kaggle_pilot_output' in p:return 'H3','original submission 58147464'
 if 'latest_kaggle_output' in p:
  return ('H2','original quality model, submission 58098330') if p.endswith('joblib') else ('REPLAY / TREE' if 'dense_1' in p else 'TREE','H2 member reused with local selector')
 if 'component_tree_benchmark' in p:return 'TREE','reused saved quality model and selected dense average'
 if 'saved_prediction_benchmark' in p:return 'REPLAY','reused saved quality model and selected member 1'
 if 'notebook_runs/' in p:return 'H5','full-data five-epoch run, recovered native test export'
 if 'structure_controlled_full' in p:
  k=p.split('/models/')[1][:2];return k,'original epoch 3 used to resume E4 through E6' if k=='E4' else 'epoch 5 reused'
 if 'stage3a_' in p:return 'interrupted width 2','partial alternate continuation stopped in epoch 76, selected completed width-2 stage A3'
 if 'widened_' in p:return 'initialization','transferred into A3 or W4 before training'
 if p.endswith('last.pt'):return 'resume file','use selected checkpoint from the same training series'
 if 'width_ablation' in p:
  if p.endswith('.pkl'):return ('W4' if '_4ch.' in p else 'W8'),'frozen settings for P and trained selector for F'
  if p.endswith('/best.pt'):return 'initialization','epoch zero width 1'
  for i in (1,2,3):
   if f'stage{i}_' in p:return f'A{i}','selected stage checkpoint'
  return 'W4R / W4P / W4G / W4F','selected epoch 96'
 if 'normalized_unet_tuned_full' in p:
  for k,v in [('medium_lr','TM'),('low_lr','TL'),('regularized','TR'),('precision_loss','TP / TC')]:
   if k in p:return v,'selected trial checkpoint'
  return 'TP / TC','selection export, use corresponding trial'
 if 'multiview_full' in p:return 'W8R / W8P / W8G / W8F','selected epoch 9'
 if 'normalized_unet_full' in p:return 'U / UC','selected epoch 9'
 raise ValueError(p)
rows=list(csv.DictReader((a/'weights.csv').open(encoding='utf-8-sig')))
for r in rows:r['role'],r['decision']=decision(r['path'])
with (a/'weight_decisions.csv').open('w',encoding='utf-8-sig',newline='') as h:
 w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
print('Reviewed',len(rows),'objects',len(set(x['sha256'] for x in rows)),'hashes')

