"""Stream the workspace inventory and all reachable research revisions. Read-only."""
from pathlib import Path as P
import re,subprocess,hashlib,csv,json,os,ijson,zipfile,collections,xml.etree.ElementTree as ET
D=P('research_final/research_data')
def save(name,rows,fields):
 with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)
def git(r,*args):
 return subprocess.check_output(['git','-C',r,'-c','core.quotePath=false',*args],encoding='utf-8',errors='replace')
def scan(f):
 h=hashlib.sha256();n=e=o=0;fail=[];head='';shapes=[]
 for c in ijson.items(f,'cells.item',use_float=True):
  s=''.join(c.get('source',[])).strip().replace('\r','')
  if c.get('cell_type')=='markdown' and not head and s:head=s.splitlines()[0][:100]
  if c.get('cell_type')!='code':continue
  h.update((('\n' if n else '')+s).encode());n+=1;e+=int(c.get('execution_count') is not None);o+=len(c.get('outputs',[]))
  fail.extend(a.get('ename','Error') for a in c.get('outputs',[]) if a.get('output_type')=='error')
  shapes+=re.findall(r'(?im)^\s*((?:IMG(?:SZ|_SIZE)|EPOCHS|BATCH_SIZE|SEED|LR|MODEL_NAME|THRESHOLD)\s*=\s*[\w.\'"-]+)',s)
 return [n,e,o,','.join(fail),head,' | '.join(dict.fromkeys(shapes))[:240],h.hexdigest()]
files=collections.Counter(); docs=[];notebooks=[];marks=[];hist=[];commits=[];seen={};changes=[]
for root,ds,fs in os.walk('.'):
 ds[:]=[x for x in ds if x not in ('.venv','.git','node_modules','__pycache__','.pytest_cache','research_final','solar_streaming_deps')]
 for file in fs:
  p=P(root,file);x=p.suffix.lower();size=p.stat().st_size;rel=p.as_posix()
  files[(p.parts[0] if len(p.parts)>1 else '.',x)]+=1
  if x in ['.pt','.pth','.ckpt','.pkl','.onnx']:marks.append((rel,size))
  if x=='.ipynb':
   try:
    with p.open('rb') as f:result=scan(f)
    notebooks.append([rel,size]+result)
   except Exception as ex:print(p,type(ex).__name__)
  if x in ['.md','.pptx','.pdf','.py','.log','.yaml','.toml'] and not file.startswith('~'):
   meta=[]
   if x=='.pptx':
    with zipfile.ZipFile(p) as z:
     for s in sorted((s for s in z.namelist() if re.fullmatch('ppt/slides/slide[0-9]+.xml',s)),key=lambda t:int(re.search(r'(\d+)',t)[1])):
      meta.append(' '.join(a.text or '' for a in ET.fromstring(z.read(s)).iter() if a.tag.endswith('}t'))[:100])
   elif x in ('.md','.py','.log'):
    with p.open(errors='ignore',encoding='utf-8-sig') as f:
     for line in f:
      if x=='.log':
       if re.search('error|failed|non.finite|stopp|best.*epoch|report.*pq',line[:250],re.I):meta.append(re.sub(r'https?://\S+','',line.strip())[:110]);meta=meta[-4:]
      elif line.startswith(('#' if x=='.md' else ('def ','class '))):meta.append(line.strip()[:85])
   docs.append([rel,size,len(meta),' | '.join(meta)[:2400]])
save('local_notebooks.csv',notebooks,'path bytes code executed outputs errors title settings code_sha256')
save('document_index.csv',docs,'path bytes indexed_lines_or_slides content_sample')
save('workspace_counts.csv',[[*k,v] for k,v in files.items()],'folder suffix count')
save('checkpoint_index.csv',marks,'path bytes')
for r in ['.','custom-Unet','Filters','UNet-PyTorch']:
 main=set(git(r,'rev-list','HEAD').splitlines())
 for rev in git(r,'log','--all','--reverse','--format=%H%x09%aI%x09%s').splitlines():
  sha,date,msg=rev.split('\t',2);commits.append([r,sha,date,msg,sha in main])
  for row in git(r,'diff-tree','--root','--no-commit-id','--no-renames','--raw','-r',sha).splitlines():
   if '\t' not in row:continue
   info,path=row.split('\t',1);blob,status=info.split()[-2:]
   if P(path).suffix.lower() not in ('.py','.md','.ipynb','.csv','.json','.yaml','.log','.pptx','.pdf','.toml'):continue
   changes.append([r,sha,date,status,path,blob])
   if status=='D' or blob in seen:continue
   seen[blob]=1
   if path.endswith('.ipynb'):
    with subprocess.Popen(['git','-C',r,'cat-file','blob',blob],stdout=subprocess.PIPE) as proc:
     try:hist.append([r,sha,date,path,blob]+scan(proc.stdout))
     except Exception:proc.stdout.close();print('invalid',path,sha[:8])
save('commits.csv',commits,'repository commit author_date subject head_ancestor')
save('git_changes.csv',changes,'repository commit author_date status path blob')
save('notebook_revisions.csv',hist,'repository commit author_date path blob code executed outputs errors title settings code_sha256')
print(len(notebooks),len(docs),len(marks),len(commits),len(hist),len(changes))
