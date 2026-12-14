"""Finish lightweight reference tables, runtime record and SHA index. No network."""
from pathlib import Path as P
import csv,json,hashlib,sys,tempfile,os,importlib.metadata as md
d=P('research_final');a=d/'kaggle_artifacts';r=d/'reports';fig=d/'figures'
def table(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,data):
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
media=P(os.getenv('FILAMENT_MEDIA',P(tempfile.gettempdir())/'filament-research-62820'))
for key in ['voicevox-python','transcribe']:sys.path.append(str(media/key))
def env(keys):
 rows=['Python '+sys.version.split()[0]]
 for p in keys.split():
  try:rows.append(p+'=='+md.version(p))
  except md.PackageNotFoundError:rows.append(p+' (metadata unavailable)')
 (r/('python_'+str(sys.version_info.minor)+'.txt')).write_text('\n'.join(rows)+'\n')
if sys.version_info.minor==12:
 env('numpy scipy pandas torch scikit-learn opencv-python pycocotools Pillow ijson matplotlib kaggle kagglesdk faster-whisper ctranslate2')
else:env('numpy python-pptx python-docx PyMuPDF pywin32 Pillow voicevox-core')
if 'manifest' not in sys.argv:sys.exit()
save(a/'unavailable_requests.csv',[e for e in table(a/'download_manifest.csv') if e['status']=='unavailable'])
save(a/'partial_sessions.csv',[e for e in table(a/'sessions.csv') if e['more']=='True'])
late={v['id']:v for file in (a/'late').glob('preflight*.json') for v in json.loads(file.read_text())}
checks=[]
for e in table(a/'late/scores.csv'):
 p=a/'late'/e['fileName'];x=late[p.stem];assert x['sha256']==sha(p)
 checks.append(dict(**e,bytes=p.stat().st_size,**{k:json.dumps(v) if isinstance(v,dict) else v for k,v in x.items()}))
save(d/'research_data/late_verification.csv',checks)
asr=[dict(slide=i,similarity=tr['similarity'],wav_sha256=tr['hash']) for i,tr in enumerate([json.loads(p.read_text(encoding='utf-8')) for p in sorted((r/'asr').glob('slide_*.json'))],1)]
save(r/'asr_final.csv',asr)
panels=json.loads((d/'research_data/roi_panels.json').read_text())
active={f['raw'] for f in panels}|{p['key'] for f in panels for p in f['panels']}
print('Atlas',len(active),'items',len({f['image'] for f in panels}),'physical images plus cover')
extra=[p.name for p in (fig/'atlas').glob('*.png') if p.stem not in active]
if extra:print('Outdated draft outputs',extra)
sources=[P('Final')/p for p in ['normalized_unet_pipeline.py','build_normalized_unet_notebook.py','unet_postprocess_filter.py','normalized_unet_tuning.py','filament_structure_experiments.py']]
for root in ['normalized_unet_full','normalized_unet_multiview_full','normalized_unet_width_ablation/width_1']:
 f=P('Final/processed_images')/root
 sources.extend([f/'experiment.json',f/'training_settings.json',f/'training_complete.json'])
sources+=list(P('論文').glob('*.pdf'))
sources+=sorted({P(p['evidence']) for p in table(d/'research_data/experiment_registry.csv') if p['stage']=='analysis' and not p['evidence'].startswith('research_final')})
save(r/'external_inputs.csv',[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(sources))])
manifest=d/'SHA256SUMS.txt'
files=sorted(p for p in d.rglob('*') if p.is_file() and p!=manifest and '__pycache__' not in p.parts)
manifest.write_text(''.join(sha(p)+'  '+p.relative_to(d).as_posix()+'\n' for p in files),encoding='utf-8')
print('Files',len(files),'bytes',sum(p.stat().st_size for p in files))

