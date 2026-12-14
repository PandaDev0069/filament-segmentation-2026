"""Merge the local follow-up into the publication tables without changing historical evidence."""
from pathlib import Path as P
import json,csv,hashlib,sys
import numpy as np,pandas as pd
from local_scores import labels
f=P('research_final');a=f/'local_evaluation';d=f/'research_data';s=a/'submissions'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rows,fields=None):
 with p.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fields or rows[0].keys(),extrasaction='ignore');w.writeheader();w.writerows(rows)
def parent(k):
 return dict(H5='H2',E4CC='E4',A1='W4R',A2='W4R',A3='W4R',TP='TC',TL='U',TM='U',TR='U',W4G='W4F',W8G='W8F').get(k,k)
def update(p,body):
 tag='## Additional evaluations on 14 December 2026'
 t=p.read_text(encoding='utf-8-sig').split(tag)[0].rstrip()+'\n\n'+tag+'\n\n'+body
 p.write_text(t,encoding='utf-8')
def table(p):
 return pd.read_csv(p,dtype=str,keep_default_na=False)
def local_checks(k,x):
 if k in ['H5','TREE','REPLAY','Y9']:
  b=pd.read_csv(P(x['source'])/'report_per_annotator.csv' if k=='Y9' else a/(k+('_report_views.csv' if k=='H5' else '_report.csv')))
  pq=2*b['matched_iou_sum' if k=='Y9' else 'iou'].sum()/(2*b.tp.sum()+b.fp.sum()+b.fn.sum())
  assert len(b)==x['report_views'] and abs(x['pooled_pq']-pq)<1e-12
  assert b['file_name' if k=='Y9' else 'stem'].nunique()==(72 if k=='Y9' else 93)
  return [pq,'',b.tp.sum(),b.fp.sum(),b.fn.sum()]
 t=pd.read_csv(a/(k+'_validation.csv'))
 assert len(t)==249 and t.image.nunique()==145 and t.annotator.nunique()==249
 assert ((t.instance_tp+t.instance_fp)==t.pred_instances).all() and ((t.instance_tp+t.instance_fn)==t.gt_instances).all()
 assert np.allclose(t.rq,2*t.instance_tp/(t.gt_instances+t.pred_instances),atol=1e-12,rtol=0)
 assert np.allclose(t.pq,t.rq*t.sq,atol=1e-12,rtol=0)
 means=t.groupby('image')[['pq','pixel_dice']].mean().mean()
 totals=[t['instance_'+i].sum() for i in ('tp','fp','fn')]
 assert abs(means.pq-x['pq'])<1e-12 and abs(means.pixel_dice-x['dice'])<1e-12 and totals==[x['total_'+i] for i in ('tp','fp','fn')]
 return [means.pq,means.pixel_dice,*totals]
def main():
 old=[r for r in read(d/'experiment_registry.csv') if not r['id'].startswith('LATE2_')]
 reg={r['id']:r for r in old}
 assert len(reg)==277
 for k in ['E4','E5','E6','TREE','REPLAY','Y9']:
  r=reg[k];r['limitation']=r['limitation'].split(' | Follow-up')[0]+' | Follow-up results under LATE2_'+k
 full=next(r for r in read(d/'submission_audit.csv') if r['ref']=='57290784')
 assert any('solar-filament-u-net-full-res,1,unet_full_image_outputs/submission.csv' in z and full['sha256'] in z for z in (f/'kaggle_artifacts/download_manifest.csv').read_text(encoding='utf8').splitlines())
 reg['FULL'].update(submission=full['ref'],public=full['publicScore'],private=full['privateScore'],limitation='Threshold selected on validation. v1 output hash links submission 57290784.',cross_reference='research_final/kaggle_artifacts/download_manifest.csv')
 sent={r['code']:r for r in map(json.loads,(a/'sent.jsonl').read_text().splitlines())}
 scores={r['fileName'][:-4]:r for r in read(a/'scores.csv')}
 partial='preview' in sys.argv
 if not partial:assert set(scores)==set(sent)==set(labels) and len(scores)==26
 new=[];receipts=[];history='Each row represents a new late file. Local scores reuse the development data indicated. All official scores come from the CLI, outside the competition ranking.\n\n|Run|Method|Local PQ|Public|Private|Receipt|\n|---|---|---:|---:|---:|---|\n'
 evidence='The rows with prefix LATE2 record new evaluations. The original entries retain historical status. Source paths below start at research_final/local_evaluation. Official scores are recorded in scores.csv and checks.jsonl.\n\n|Run|Validation or report evidence|Prediction and settings|Reference|\n|---|---|---|---|\n'
 for k,q in sorted(scores.items(),key=lambda z:z[1]['date']):
  x=json.loads((s/(k+'.json')).read_text());p=s/q['fileName']
  assert q['status'].endswith('.COMPLETE') and q['publicScore'] and q['privateScore']
  assert sha(p)==x['sha256']==sent[k]['sha256'] and q['description']==sent[k]['message']
  assert x['test_images']==180 and x['overlap_pixels']==0 and len(read(p))==x['instances']
  if x.get('checkpoint'):assert sha(P(x['checkpoint']))==x['checkpoint_sha256']
  pq,dice,tp,fp,fn=local_checks(k,x)
  par=parent(k);pr=reg[par];split='561 / 74 / 72' if k=='Y9' else '532 / 82 / 93' if k in ('H5','REPLAY','TREE') else '447 / 115 / 145' if k.startswith('E') else '562 / 145'
  source='report_per_annotator.csv in solar-filament-0-33/v9' if k=='Y9' else k+('_report.csv' if 'pooled_pq' in x else '_validation.csv')
  expr=labels[k];pdig=x.get('checkpoint_sha256','');h=x.get('settings',{})
  config=json.dumps(h,ensure_ascii=False)
  if k=='E6':config+=' cutoff 0.15'
  if not h:config=pr['hyperparameters']
  if k in ('A1','A2','A3','TP','TC','TL','TM','TR','U','UC'):config+=' epoch '+str(x['epoch'])
  opt='frozen inference' if k not in ('H5','Y9') else 'recovered archived output'
  if k in ('E4CC','E4','E5','E6'):opt='continued E4 from epoch 3 to 5'+(' and fitted candidate scorer' if k=='E6' else '')
  row=dict(order=len(old)+len(new)+1,id='LATE2_'+k,date='2026-12-14',stage='late verification',category='Supporting experiment',in_main=True,status='COMPLETE',depends_on=par,objective='Measure archived and unfinished methods on test data',hypothesis_or_question='Does the observed development score transfer?',architecture=expr,dataset='MAGFiLO 1.0 Kaggle 2026',split=split+' and 180 test',preprocessing=x.get('preprocessing','H2 normalization' if k!='Y9' else pr['preprocessing']),hyperparameters=config,training=opt,hardware='archived' if k in ('H5','Y9') else 'CPU' if k=='C' else 'RTX 3070 Ti Laptop GPU 8 GB',evaluation=('pooled' if 'pooled_pq' in x else 'image mean')+' local and Kaggle late',pq=pq,dice=dice,tp=tp,fp=fp,fn=fn,submission=q['ref'],public=q['publicScore'],private=q['privateScore'],limitation='Reused local evaluation sets. Official scores are late, outside final ranking.',commit=pr['commit'],notebook=pr['notebook'] or pr['evidence'],evidence=p.as_posix(),cross_reference=p.with_suffix('.json').as_posix(),date_basis='submission JST')
  if k=='H5':row.update(notebook='notebook_runs/solar-filament-kaggle-fixed-5epoch-20261104',depends_on='NAN',commit='local run f14232e039',training='archived 5 epochs per component, recovered test CSV',preprocessing='hybrid FP32 v2',hyperparameters=config+' 5 epochs')
  new.append(row)
  receipts.append(dict(id=k,method=expr,split=split,local_pq=pq,local_dice=dice,tp=tp,fp=fp,fn=fn,ref=q['ref'],public=q['publicScore'],private=q['privateScore'],utc=q['date'],test_images=180,predicted_images=x['predicted_images'],instances=x['instances'],overlap_pixels=0,sha256=x['sha256'],checkpoint_sha256=pdig,settings=config,status=q['status']))
  history+=f"|{k}|{expr}|{pq:.4f}|{row['public']}|{row['private']}|{q['ref']}|\n"
  evidence+=f"|LATE2_{k}|{source}|submissions/{k}.csv and {k}.json|{q['ref']}|\n"
 assert len({r['sha256'] for r in receipts})==len(receipts)
 print('Checked',len(new),'local scores, preflights, receipts and digests')
 if partial:return
 save(a/'results.csv',receipts)
 entries=old+new;save(d/'experiment_registry.csv',entries)
 save(d/'experiment_results.csv',[r for r in entries if any(r[k]!='' for k in ['pq','dice','submission'])],list(read(d/'experiment_results.csv')[0]))
 save(d/'exclusions.csv',[r for r in old if r['in_main']=='False'],list(read(d/'exclusions.csv')[0]))
 update(d/'experiment_timeline.md',history)
 update(d/'evidence_index.md',evidence)
 update(d/'excluded_experiments.md','E4–E6, REPLAY and TREE refer to historical records at the original cutoff. See the LATE2 rows for their completed evaluations. Details of exclusions and reuse are in [the local study](../local_evaluation/README.md).\n')
 print('Registry',len(entries),'results',len(read(d/'experiment_results.csv')))
if __name__=='__main__':main()

