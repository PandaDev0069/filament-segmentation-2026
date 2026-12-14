"""Read-only closure check on the four local repositories and non-tracked research programs."""
from pathlib import Path as P
import os,subprocess,csv,hashlib,re,collections,json
r=P("research_final/local_evaluation")
ext={'.pt','.pth','.onnx','.pkl','.safetensors','.hdf5','.ckpt','.weights','.h5','.joblib','.tflite','.keras','.jit','.bin','.model','.tar','.torchscript','.engine','.cbm','.ubj'}
def store(name,cols,rows):
 with (r/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
def git(repo,*a):return subprocess.check_output(['git','-C',repo,'-c','core.quotePath=false',*a],encoding='utf-8',errors='replace').splitlines()
src=[];weights=[];repos=[];states=[];past=[];obj=[]
for root,ds,fs in os.walk('.'):
 p=P(root)
 if '.git' in ds or '.git' in fs:repos.append(p.as_posix())
 ds[:]=[n for n in ds if n not in ['.git','node_modules','.venv','research_final','research_presentation','__pycache__','.pytest_cache','solar_streaming_deps']]
 for file in fs:
  path=p/file;s=path.suffix.lower()
  if s not in ext|{'.py','.ipynb'}:continue
  size=path.stat().st_size
  with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  if s in ext:
   weights.append([path.as_posix(),size,sha])
  else:
   code=path.read_text(encoding='utf-8-sig',errors='ignore') if s=='.py' else '\n'.join(''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8-sig'))['cells'] if c['cell_type']=='code') if size else ''
   src.append([path.as_posix(),size,sha,','.join(sorted(set(re.findall(r'(?i)\b(?:UNet|ThreeLevelUNet|StructureUNet|YOLO\w*|AdamW|CLAHE|Laplacian|SAM\w{0,2}|affinity|cldice|predict_instances|seg_evaluate|xgboost|resnet\d+|efficientnet\w*)\b',code))))])
for repo in repos:
 refs=git(repo,'for-each-ref','--format=%(refname) %(objectname)')
 states.extend([[repo,*s.split(' ',1)] for s in refs])
 for line in git(repo,'rev-list','--objects','--all','--reflog','HEAD'):
  blob,_,path=line.partition(' ')
  if P(path).suffix.lower() in ext:past.append([repo,blob,path])
  if P(path).suffix.lower() in {'.py','.ipynb'}:obj.append([repo,blob,path])
 print(repo,len(git(repo,'rev-list','--all')),len(refs))
store('programs.csv','path bytes sha256 tokens',src);store('weights.csv','path bytes sha256',weights)
store('heads.csv','repository ref hash',states);store('weight_history.csv','repository blob path',past);store('source_history.csv','repository blob path',obj)
print('programs',len(src),'weights',len(weights),'weight history',len(past),'source history',len(obj))
print('Historical weights',past[:5])

