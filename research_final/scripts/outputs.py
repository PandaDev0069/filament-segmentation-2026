from recover import *
import base64,datetime,collections,ijson
from urllib.parse import urlsplit
from pathlib import PurePosixPath
from kaggle.api.kaggle_api_extended import ApiListKernelFilesRequest
md5s={}
def index():
 for root,ds,fs in os.walk('.'):
  ds[:]=[x for x in ds if x not in ('.venv','.git','node_modules','__pycache__','.pytest_cache','solar_streaming_deps','MAGFilo_1.0_Kaggle_2026','solar_filament_tiles','prepared','predictions','processed','cache','checkpoints')]
  for file in fs:
   p=P(root,file)
   if p.suffix.lower() not in ('.raw','.csv','.json','.ipynb','.log','.gz','.png','.jpg') or p.stat().st_size>4000000:continue
   if p.suffix in ('.png','.jpg','.json') and re.search(r'\d{10}',file):continue
   with p.open('rb') as f:
    h=hashlib.file_digest(f,'sha256').hexdigest();f.seek(0)
    md5s[base64.b64encode(hashlib.file_digest(f,'md5').digest()).decode()]=(p.as_posix(),h)
   known.setdefault(h,p.as_posix())
def extra():
 arr=[];seen=set()
 for page in range(1,20):
  rows=call(api.kernels_list,competition=C,page=page,page_size=100)
  for obj in rows:
   i=json.loads(str(obj))
   if i['ref'] not in seen:
    arr.append({k:i[k] for k in ['ref','title','lastRunTime']});seen.add(i['ref'])
  if len(rows)<100:break
  time.sleep(1.2)
 csvout('competition_index.csv',arr);print('competition',len(arr),flush=True)
def subs():
 results=[]
 for m in read('submissions.csv'):
  i=int(m['ref']);path=m['fileName'];n=int(m['totalBytes']);version=m['scriptVersionId'];rid='submission/'+str(i)
  try:
   match=next((p for p in P('Best').rglob(str(i)+'.raw') if p.stat().st_size==n),None)
   if match:
    data=match.read_bytes()
   else:
    time.sleep(1.15)
    def fetch():
     with api.build_kaggle_client() as k:
      r=ApiDownloadSubmissionRequest();r.submission_id=i
      with k.competitions.competition_api_client.download_submission(r) as res:
       res.raise_for_status();return res.content
    data=call(fetch)
   assert n==len(data) and n<2_000_000
   dest,h=store(rid,version,path,A/'submissions'/f'{i}.csv',data,'submission identity incl. rejected masks')
   results.append(dict(ref=i,path=dest,sha256=h,lines=len(data.splitlines())-1))
  except Exception as e:
   logrow(rid,version,path,'','unavailable',n,error(e));print(i,error(e),flush=True)
 csvout('submission_files.csv',results)
def session(ref,v,tok):
 with api.build_kaggle_client() as k:
  r=req(ApiListKernelSessionOutputRequest,ref,v);r.page_size=200
  if tok:r.page_token=tok
  return k.kernels.kernels_api_client.list_kernel_session_output(r)
def files(ref,v,tok):
 with api.build_kaggle_client() as k:
  r=req(ApiListKernelFilesRequest,ref,v);r.page_size=200
  if tok:r.page_token=tok
  return k.kernels.kernels_api_client.list_kernel_files(r)
def run(m):
 ref,v=m['ref'],m['currentVersionNumber'];slug=ref.split('/')[1]
 if not v or slug.startswith('rsna') or ref.startswith('azim'):return
 d=A/'outputs'/slug/f'v{v}';d.mkdir(exist_ok=True,parents=True)
 if (d/'receipt.json').exists():return
 x=dict(ref=ref,version=v,listed=0,more=False,created_utc='',status='',failure='',log='',saved=0)
 try:
  time.sleep(1.3)
  st=json.loads(str(call(api.kernels_status,ref+'/'+v)));x.update(status=st['status'],failure=clean(st.get('failureMessage') or '')[:500])
 except Exception as e:x['status']=error(e)
 try:
  tok=None;vis=0
  for page in range(10):
   time.sleep(1.4)
   a=call(session,ref,v,tok);x['listed']+=len(a.files or [])
   if not page:
    if a.log:
     data=gzip.compress(clean(a.log).encode(),mtime=0)
     x['log']=store(ref,v,'session.log',d/'log.json.gz',data,'gzip session log')[0]
    else:logrow(ref,v,'session.log','','empty',0,'no log returned')
    if a.files:
     time.sleep(1.3)
     b=call(files,ref,v,None)
     if b.files:
      x['created_utc']=b.files[0].creation_date
      for f in b.files:
       if re.search(r'\.(pt|pth|onnx|ckpt|h5|pkl|safetensors)$',f.name,re.I):logrow(ref,v,f.name,'','metadata',f.size,'checkpoint or estimator')
   for f in a.files or []:
    path=f.file_name;bn=PurePosixPath(path).name
    pic=bool(re.search(r'(curve|plot|preview|result|confusion|graph|example|sample|comparison|predict|visual|valid.*pred).*\.(png|jpe?g)$',bn,re.I))
    if re.search(r'(cache|/tiles/|/labels/|/images/|/masks/|/targets/|/runs/.*batch|\d{12})',path,re.I) or not (re.search(r'\.(csv|json|ya?ml|log|txt)$',bn,re.I) or pic) or (pic and vis>=2) or x['saved']>=26:
     logrow(ref,v,path,'','skip','','cache, model, non-tabular or sample cap');continue
    try:
     dest=d/re.sub(r'[^\w.-]','_',bn)
     if dest.exists():dest=d/(str(x['saved'])+'_'+dest.name)
     with requests.get(f.url,stream=True,timeout=30) as out:
      out.raise_for_status();n=int(out.headers.get('Content-Length',-1))
      md=re.search(r'md5=([^,]+)',out.headers.get('x-goog-hash',''))
      if md and md[1] in md5s:
       p,h=md5s[md[1]];logrow(ref,v,path,p,'reuse',n,'GCS hash match',h);continue
      if n>2_000_000 or n<0:
       logrow(ref,v,path,'','skip',n,'size over 2 MB or missing length');continue
      data=out.content
     if not pic:data=clean(data.decode('utf-8',errors='replace')).encode()
     p,h=store(ref,v,path,dest,data,'plot / prediction sample' if pic else 'metrics, predictions or configuration')
     if md:md5s[md[1]]=(p,h)
     vis+=int(pic);x['saved']+=1
    except Exception as e:logrow(ref,v,path,'','unavailable','',error(e))
   tok=a.next_page_token;x['more']=bool(tok)
   if not tok:break
   if page>=1 and (len(a.log or '')>2_000_000 or all(re.search(r'cache|tiles|\d{12}',f.file_name) for f in a.files)):break
  if tok:logrow(ref,v,'remaining pages','','partial','','dense cache or repeated log, incremental limit')
 except Exception as e:
  x['error']=error(e);logrow(ref,v,'session','','unavailable','',error(e))
 (d/'receipt.json').write_text(json.dumps(x,default=str,ensure_ascii=False),encoding='utf-8')
 print(slug,v,x['status'],x['listed'],x.get('error',''),flush=True)
if __name__=='__main__':
 index()
 if 'subs' in sys.argv:subs()
 if 'extra' in sys.argv:extra()
 if 'sessions' in sys.argv:
  with cf.ThreadPoolExecutor(2) as ex:
   list(ex.map(run,sorted(read('versions.csv'),key=lambda m:('filament-' not in m['ref'], -int(m['currentVersionNumber'] or 0)))))
  csvout('sessions.csv',[json.loads(p.read_text(encoding='utf-8')) for p in A.glob('outputs/*/*/receipt.json')])
