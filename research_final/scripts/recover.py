"""Read-only Kaggle recovery. Run from the workspace root. Never execute pulled code."""
import csv, hashlib, json, re, time, sys, os, pathlib as pl, threading, concurrent.futures as cf, requests, gzip
from kaggle import api
from kaggle.api.kaggle_api_extended import ApiGetKernelRequest, ApiListKernelSessionOutputRequest,ApiDownloadSubmissionRequest
P=pl.Path
A=P('research_final/kaggle_artifacts')
C='filament-segmentation-2026'
L=threading.Lock()
def csvout(name,items):
 if not items:return
 with (A/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for i in items for k in i)));w.writeheader();w.writerows(items)
def read(name):return list(csv.DictReader((A/name).open(encoding='utf-8-sig')))
def clean(s):
 s=re.sub(r'(?i)(?:https?://)[^\s"<>\\]+[?][^\s"<>\\]*(?:signature|token|credential)[^\s"<>\\]*','[signed URL removed]',s)
 return re.sub(r'(?i)(?:KGAT_[a-z0-9_-]{10,}|hf_[a-z0-9]{20,}|ghp_[a-z0-9]{20,}|(?:bearer\s+|(?:api[_-]?key|kaggle_key|access_token|password)[ =:\x22\x27\\]+)[a-z0-9._/-]{12,})','[redacted]',s)
def error(e):
 return type(e).__name__+' '+str(getattr(getattr(e,'response',None),'status_code',''))
def call(fn,*args,**kw):
 for i in range(3):
  try:return fn(*args,**kw)
  except Exception as e:
   if ('40' in error(e)) or i==2:raise
   time.sleep(5+10*i)
def req(typ,ref,v):
 r=typ();r.user_name,r.kernel_slug=ref.split('/')
 if v:r.version_label='v'+str(v)
 return r
def source(ref,v):
 with api.build_kaggle_client() as k:return k.kernels.kernels_api_client.get_kernel(req(ApiGetKernelRequest,ref,v))
def logrow(ref,v,path,dest,status,size,why,sha=''):
 with L:
  with (A/'download_manifest.csv').open('a',encoding='utf-8',newline='') as f:csv.writer(f).writerow([ref,v,path,dest,status,size,why,sha])
def store(ref,v,path,dest,data,reason):
 h=hashlib.sha256(data).hexdigest()
 with L:
  old=known.get(h)
  if not old:
   dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(data);known[h]=dest.as_posix()
 logrow(ref,v,path,old or dest.as_posix(),'reuse' if old else 'saved',len(data),reason,h)
 return old or dest.as_posix(),h
def nbhash(s):
 try:return hashlib.sha256('\n'.join(''.join(c['source']).strip() for c in json.loads(s)['cells'] if c['cell_type']=='code').replace('\r','').encode()).hexdigest()
 except Exception:return ''
known={}
def discover(resume=False):
 mine=[json.loads(str(x)) for x in api.kernels_list(mine=True,page_size=200)]
 public=[json.loads(str(x)) for x in api.kernels_list(competition=C,page_size=200)]
 csvout('competition_index.csv',[{k:i[k] for k in ['ref','title','lastRunTime']} for i in public])
 subs=[json.loads(str(x)) for x in api.competition_submissions(C,page_size=200)]
 csvout('submissions.csv',[{k:i[k] for k in ['ref','totalBytes','date','fileName','publicScore','privateScore','status','errorDescription']}|dict(notebook=i['url'].split('?')[0][6:] if (i.get('url') or '').startswith('/code/') else '',scriptVersionId=(i.get('url') or '').partition('scriptVersionId=')[2]) for i in subs])
 print('mine, competition, submissions',len(mine),len(public),len(subs),flush=True)
 if not resume:
  with (A/'download_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerow('identifier version original_path destination status bytes relevance_or_skip_reason sha256'.split())
 results=read('versions.csv') if resume else []
 index=read('account_screen.csv') if resume else []
 for i in results:known[i['sha256']]=i['path']
 def pull(job):
  ref,v=job
  try:
   time.sleep(1.9);ans=call(source,ref,v);m=json.loads(str(ans.metadata));s=ans.blob.source or ''
   actual=m['currentVersionNumber']
   if v and int(actual)!=v:raise ValueError('version mismatch')
   related=C in m['competitionDataSources'] or re.search(r'(?i)(magfilo|filament|solar|sloar)',ref+' '+m['title']+' '+s)
   if ref.split('/')[-1].startswith('rsna-knee-'):related=False
   if not v:
    index.append(dict(ref=ref,related=bool(related),versions=actual,competition=' '.join(m['competitionDataSources'])))
    if not related:
     logrow(ref,actual,'metadata + source','', 'screened',len(s.encode()),'No solar project link, discarded');return
   d=A/'sources'/ref.split('/')[1]
   dest,h=store(ref,actual,'source',d/('v'+str(actual)+('.ipynb' if m['kernelType']=='notebook' else '.py')),clean(s).encode(),'source and embedded output')
   results.append({k:m[k] for k in ['ref','id','currentVersionNumber','title','lastRunTime','machineShape','enableGpu','enableTpu','competitionDataSources','datasetDataSources','kernelDataSources','dockerImage']}|dict(path=dest,sha256=h,code_sha256=nbhash(s)))
   if not v:print(ref,actual,flush=True)
  except Exception as e:
   logrow(ref,v or 'latest','source','','unavailable','',error(e));print('failed',ref,v,error(e),flush=True)
 with cf.ThreadPoolExecutor(2) as ex:
  list(ex.map(pull,[(i['ref'],None) for i in mine+[dict(ref='azimahmadzadeh/self-evaluation-notebook')] if i['ref'] not in {x['ref'] for x in index}]))
  csvout('account_screen.csv',sorted(index,key=lambda x:x['ref']))
  csvout('versions.csv',results)
  jobs=[(m['ref'],v) for m in list(results) if m['ref'].startswith('pandadev') for v in range(1,int(m['currentVersionNumber'] or 1)) if (m['ref'],str(v)) not in {(x['ref'],str(x['currentVersionNumber'])) for x in results}]
  print('history',len(jobs),flush=True)
  list(ex.map(pull,jobs))
 csvout('versions.csv',sorted(results,key=lambda x:(x['ref'],int(x['currentVersionNumber'] or 0))))
if __name__=='__main__' and 'discover' in sys.argv:discover('resume' in sys.argv)

