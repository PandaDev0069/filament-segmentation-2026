"""Read-only Kaggle CLI status check. Never re-submit on a timeout."""
import subprocess,json,sys,time,csv,io,datetime
from pathlib import Path
r=Path('research_final/kaggle_artifacts/late')
ids={'59815212':'W4F','59815265':'W4R','59815268':'W8F','59815689':'W8R'}
def refresh():
 data=subprocess.check_output([str(Path(sys.executable).parent/'kaggle.exe'),'competitions','submissions','filament-segmentation-2026','--csv'],encoding='utf-8')
 rows=[a for a in csv.DictReader(io.StringIO(data)) if a['ref'] in ids]
 assert len(rows)==4 and all(a['fileName']==ids[a['ref']]+'.csv' for a in rows)
 with (r/'scores.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
 with (r/'checks.jsonl').open('a') as f:f.write(json.dumps({'checked':datetime.datetime.now(datetime.timezone.utc).isoformat(),'entries':rows})+'\n')
 print([(a['fileName'],a['status'],a['publicScore'],a['privateScore']) for a in rows],flush=True)
 return all(a['status'].split('.')[-1] in ('COMPLETE','ERROR','CANCELLED') for a in rows)
for i in range(16 if 'poll' in sys.argv else 1):
 if i:time.sleep(60)
 if refresh():break

