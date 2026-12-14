"""Read-only unless explicit upload flag plus validated IDs. Never resubmit a pending file."""
from pathlib import Path as P
import csv,hashlib,subprocess,io,json,time,sys,datetime,re
a=P('research_final/local_evaluation');f=a/'submissions';comp='filament-segmentation-2026'
cli=str(P(sys.executable).parent/'kaggle.exe')
def command(*args):
 return subprocess.check_output([cli,'competitions',*args],encoding='utf-8',timeout=120)
def query():
 rows=list(csv.DictReader(io.StringIO(command('submissions',comp,'--csv','--page-size','100'))))
 assert len(rows)>=4
 actual={r['fileName'].split('.')[0]:r for r in rows if r['description'].startswith('Local audit 20261214 |')}
 with (a/'scores.csv').open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(actual.values())
 with (a/'checks.jsonl').open('a') as h:h.write(json.dumps(dict(checked=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=list(actual.values())))+'\n')
 print('Scores',[(c,v['publicScore'],v['privateScore'],v['ref']) for c,v in actual.items()],flush=True)
 return actual
labels={'H5':'Full five epoch hybrid FP32','TREE':'H2 ensemble selected recipe','REPLAY':'H2 member 1 selected recipe','C':'Classical candidates','U':'Original U-Net','UC':'U-Net calibrated','TP':'Precision loss raw','TC':'Precision loss calibrated','TL':'Low LR','TM':'Medium LR','TR':'Regularized','Y9':'Recovered YOLO26s v9','A1':'Width 1 stage 1','A2':'Width 1 signed head','A3':'Width 2 signed head','E1':'mask','E2':'spine','E3':'connectivity','E4':'affinity','E4CC':'affinity CC control','E5':'reconnection','E6':'scorer'}
for w in ['4','8']:
 labels['W'+w+'P']='Width '+w+' tuned postprocessing'
 labels['W'+w+'G']='Width '+w+' fixed candidates without selector'
def main():
 done=query()
 if sys.argv[1:2]!=['upload']:return
 codes=sys.argv[2:]
 limits=command('submission-limits',comp)
 assert int(re.search(r'Remaining today:\s*(\d+)',limits)[1])>=len(codes)
 old={r['sha256'] for p in ('submission_audit','late_verification') for r in csv.DictReader(open('research_final/research_data/'+p+'.csv',encoding='utf-8-sig'))}
 sent=a/'sent.jsonl'
 prior=[json.loads(s) for s in sent.read_text().splitlines()] if sent.exists() else []
 for c in codes:
  if c in done or any(v['code']==c for v in prior):continue
  info=json.loads((f/(c+'.json')).read_text())
  p=f/(c+'.csv');digest=hashlib.sha256(p.read_bytes()).hexdigest()
  assert info['sha256']==digest and info['id']==c and info['test_images']==180 and info['overlap_pixels']==0 and info['instances']>0
  assert c in labels and (info.get('pq',info.get('pooled_pq',0))>0)
  if digest in old or any(v['sha256']==digest for v in prior):print('Duplicate skipped',c,flush=True);continue
  msg='Local audit 20261214 | '+c+' | '+labels[c]+' | '+digest[:12]
  row=dict(code=c,sha256=digest,attempted=datetime.datetime.now(datetime.timezone.utc).isoformat(),message=msg)
  with sent.open('a') as s:s.write(json.dumps(row)+'\n')
  prior.append(row)
  print(c,command('submit',comp,'-f',str(p),'-m',msg,'-q'),flush=True);time.sleep(4)
 query()
if __name__=='__main__':main()

