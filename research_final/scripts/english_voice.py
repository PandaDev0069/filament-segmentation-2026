"""Synthesize English speaker notes locally. The Piper model paths can be set with FILAMENT_MEDIA."""
import os,csv,sys,wave,json,tempfile,re,hashlib,io
from pathlib import Path as P
base=P('research_presentation/revision_20261214').resolve()
def script():
 notes=[]
 for part in (base/'narration_script.md').read_text(encoding='utf-8-sig').split('## ')[1:]:
  head,text=part.strip().split('\n',1)
  idx,title=head.split(' · ')
  assert int(idx)==len(notes)+1
  notes.append((int(idx),title.strip(),text.strip()))
 return notes
def run():
 import numpy as np
 media=P(os.environ.get('FILAMENT_MEDIA',P(tempfile.gettempdir())/'filament-research-62820'))
 sys.path.insert(0,str(media/'voice'))
 from piper_tts import PiperVoice,SynthesisConfig
 voice=PiperVoice.load(media/'en_US-lessac-medium.onnx')
 pron={'U-Net':'you net','H-alpha':'hydrogen alpha','MAGFiLO':'Mag Filo','YOLO':'yolo','CLAHE':'clah hey','clDice':'C L Dice','IoU':'I O U','PQ':'P Q','SQ':'S Q','RQ':'R Q','SAM':'Sam','H2':'H two','H3':'H three','Y9':'Y nine','E1':'E one','E2':'E two','E3':'E three','E4':'E four','E5':'E five','E6':'E six','GPU':'G P U','RLE':'R L E','Yuan':'Yuen'}
 cfg=SynthesisConfig(length_scale=1.07,sentence_silence=.28)
 cache=base/'audio';rows=[]
 for n,title,text in script():
  dest=cache/f'slide_{n:02d}.wav';src=dest.with_suffix('.json')
  key=hashlib.sha256((text+str(pron)).encode()).hexdigest()
  meta=json.loads(src.read_text()) if src.exists() else {}
  if meta.get('script')==key and dest.exists() and meta['sha256']==hashlib.sha256(dest.read_bytes()).hexdigest():
   rows.append(meta);continue
  say=text.replace('\n\n',' ')
  for x,y in pron.items():say=re.sub(r'(?<![A-Za-z])'+re.escape(x)+r'(?![a-z])',y,say)
  parts=[]
  for sentence in re.split(r'(?<=[.?!])\s+',say.strip()):
   b=io.BytesIO()
   with wave.open(b,'wb') as snd:voice.synthesize_wav(sentence,snd,syn_config=cfg)
   with wave.open(io.BytesIO(b.getvalue()),'rb') as wf:
    sr=wf.getframerate()
    a=np.frombuffer(wf.readframes(wf.getnframes()),'<i2').astype(float)
   idx=np.flatnonzero(abs(a)>130)
   parts.extend([a[max(0,idx[0]-round(.05*sr)):idx[-1]+round(.085*sr)],np.zeros(round(.68*sr))])
  parts[-1]=np.zeros(round(2*sr))
  x=np.concatenate([np.zeros(round(.24*sr))]+parts)
  gain=min(31000/max(abs(x)),32768*10**(-23.5/20)/np.sqrt(np.mean(x*x)))
  a=(gain*x).round().astype('<i2')
  with wave.open(str(dest),'wb') as w:w.setparams((1,2,sr,0,'NONE','NONE'));w.writeframes(a.tobytes())
  sec=len(a)/sr
  row=dict(slide=n,title=title,words=len(text.split()),audio_seconds=round(sec,5),advance_seconds=round(np.ceil((sec+.08)*10)/10,1),wpm=round(len(text.split())*60/sec,1),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),script=key)
  rows.append(row);src.write_text(json.dumps(row,indent=2),encoding='ascii')
  print(n,round(sec,1),row['wpm'],flush=True)
 with (base/'slide_timings.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':run()

