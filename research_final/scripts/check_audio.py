"""Offline speech recognition using a cached Japanese-capable Whisper model. No downloads."""
import os,tempfile,sys,time,difflib,unicodedata,re,json,hashlib,wave
from pathlib import Path as P
tmp=P(os.environ.get('FILAMENT_MEDIA',P(tempfile.gettempdir())/'filament-research-62820'))
sys.path.insert(0,str(tmp/'transcribe'))
from faster_whisper import WhisperModel
d=P('research_final/narration/audio');out=P('research_final/reports/asr');out.mkdir(exist_ok=True)
model=WhisperModel(str(next((tmp/'whisper-models/models--Systran--faster-whisper-small/snapshots').glob('*'))),device='cpu',cpu_threads=4,compute_type='int8',local_files_only=True)
def norm(t):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',t).lower())
for n in reversed(range(1,1+len(list(d.glob('slide_*.wav'))))):
 p=d/f'slide_{n:02d}.wav';q=p.with_suffix('.json');target=out/q.name
 if 'ready' in sys.argv and not q.exists():continue
 deadline=time.time()+880
 while not q.exists() and time.time()<deadline:time.sleep(3)
 meta=json.loads(q.read_text(encoding='utf-8'));raw=meta['timing']['sha256']
 if not target.exists() or json.loads(target.read_text(encoding='utf-8'))['hash']!=raw:
  for previous in out.glob('slide_*.json'):
   report=json.loads(previous.read_text(encoding='utf-8'))
   if report['hash']==raw:
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');break
 if target.exists() and json.loads(target.read_text(encoding='utf-8'))['hash']==raw:continue
 import numpy as np
 from scipy.signal import resample_poly
 with wave.open(str(p),'rb') as w:pcm=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
 segments,info=model.transcribe(resample_poly(pcm,2,3),language='ja',beam_size=3,condition_on_previous_text=False,initial_prompt='太陽フィラメント、Hα 線、Dice、PQ、IoU、U-Net、観測日、個体分割、検証、前景、候補、注釈者。')
 txt=''.join(a.text for a in segments)
 src=''.join(r['text'] for r in meta['records'])
 score=round(difflib.SequenceMatcher(None,norm(src),norm(txt),autojunk=False).ratio(),4)
 target.write_text(json.dumps(dict(hash=raw,similarity=score,reference=src,recognized=txt),ensure_ascii=False,indent=2),encoding='utf-8')
 print(n,score,flush=True)
