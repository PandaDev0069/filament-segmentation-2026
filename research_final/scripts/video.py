"""Render synchronized, searchable-by-time stills and verify every frame and audio track."""
import subprocess as sp,os,sys,json,tempfile,csv,wave,hashlib,math
from pathlib import Path as P
import numpy as np
from PIL import Image
base=P('research_final').resolve()
ff=next((P(os.environ.get('FILAMENT_MEDIA',P(tempfile.gettempdir())/'filament-research-62820'))/'media/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
v=base/'presentations/research_presentation_ja.mp4';slides=base/'reports/qa/slides';na=base/'narration'
cfg=list(csv.DictReader((na/'slide_timings.csv').open(encoding='utf-8-sig')))
sr=24000;fps=10
def source(i):
 p=na/f'audio/slide_{i:02d}.wav'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==cfg[i-1]['sha256']
 with wave.open(str(p),'rb') as w:
  assert w.getframerate()==sr and w.getnchannels()==1 and w.getsampwidth()==2
  return w.readframes(w.getnframes())
def run():
 with tempfile.TemporaryDirectory(prefix='filament_video_') as tmp:
  d=P(tmp);seq=d/'sequence.txt';wav=d/'all.wav'
  seqs=['ffconcat version 1.0'];t=0;caps=['WEBVTT\n'];marks=[]
  def clock(s):
   ms=round(s*1000);return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d}.{ms%1000:03d}'
  with wave.open(str(wav),'wb') as w:
   w.setparams((1,2,sr,0,'NONE','NONE'))
   for i,r in enumerate(cfg,1):
    frames=round(float(r['advance_seconds'])*fps);delta=frames/fps
    file=f"file '{(slides/f'{i:02d}.png').as_posix()}'"
    seqs.extend([file,'option framerate 10',f'duration {delta:.1f}'])
    pcm=source(i);padding=2*round(sr*delta)-len(pcm);assert 0<padding<sr//2
    w.writeframes(pcm+bytes(padding))
    meta=json.loads((na/f'audio/slide_{i:02d}.json').read_text(encoding='utf-8'))
    for seg in meta['records']:
     caps.append(clock(t/fps+seg['start'])+' --> '+clock(t/fps+seg['end']+.3)+'\n'+seg['text']+'\n')
    marks.append([i,clock(t/fps),clock(t/fps+delta),r['title']])
    t+=frames
  seq.write_text('\n'.join(seqs+[file,'option framerate 10','']),encoding='utf-8')
  v.with_suffix('.vtt').write_text('\n'.join(caps),encoding='utf-8')
  with (na/'chapters.csv').open('w',encoding='utf-8-sig',newline='') as fp:
   wr=csv.writer(fp);wr.writerow(['slide','start','end','title']);wr.writerows(marks)
  sp.run([ff,'-v','error','-y','-f','concat','-safe','0','-i',seq,'-i',wav,'-vf','fps=10,format=yuv420p','-c:v','libx264','-preset','veryfast','-tune','stillimage','-crf','17','-g','100','-threads','4','-c:a','aac','-b:a','128k','-ar','48000','-metadata:s:a:0','language=jpn','-movflags','+faststart','-t',str(t/fps),v],check=True)
  print('Encoded',t/fps,v.stat().st_size,flush=True)
def audit():
 times=np.cumsum([0]+[round(float(r['advance_seconds'])*fps) for r in cfg])
 aud=sp.check_output([ff,'-v','error','-i',v,'-vn','-ar',str(sr),'-ac','1','-f','s16le','pipe:1'])
 actual=np.frombuffer(aud,'<i2');assert abs(len(actual)/sr-times[-1]/fps)<.05
 report=[]
 proc=sp.Popen([ff,'-v','error','-i',v,'-an','-vf','scale=160:90:flags=area','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],stdout=sp.PIPE)
 for i,r in enumerate(cfg,1):
  x=np.frombuffer(source(i),'<i2').astype(float);start=int(times[i-1]*sr/fps)
  cor=float(np.corrcoef(x,actual[start:start+len(x)])[0,1])
  ref=np.array(Image.open(slides/f'{i:02d}.png').convert('RGB').resize((160,90),Image.Resampling.BOX),dtype='int16')
  diffs=[]
  for _ in range(times[i-1],times[i]):
   b=proc.stdout.read(160*90*3)
   if len(b)!=160*90*3:raise ValueError((i,len(b)))
   fr=np.frombuffer(b,'uint8').reshape(ref.shape);diffs.append(float(abs(ref-fr).mean()))
  report.append(dict(slide=i,frames=int(times[i]-times[i-1]),start=float(times[i-1]/fps),end=float(times[i]/fps),max_frame_error=round(max(diffs),4),pcm_correlation=round(cor,6)))
 assert not proc.stdout.read() and proc.wait()==0
 (base/'reports/qa/movie.json').write_text(json.dumps(report,indent=1))
 print('Decoded',times[-1],'frames. Max RGB MAE',max(r['max_frame_error'] for r in report),'min audio correlation',min(r['pcm_correlation'] for r in report))
 assert all(r['max_frame_error']<4 and r['pcm_correlation']>.975 for r in report)
if __name__=='__main__':
 if 'check' not in sys.argv:run()
 audit()

