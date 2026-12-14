"""Measure phrase boundaries in PCM, edit silence alone, match slide RMS, audit final WAV."""
from voice import *
def readwav(p):
 with wave.open(str(p),'rb') as w:return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)
def quiet(pcm,b=240):
 return np.sqrt(np.mean(pcm[:len(pcm)//b*b].reshape(-1,b)**2,axis=1))<95
def process(p):
 meta=json.loads(p.read_text(encoding='utf-8'));path=p.with_suffix('.wav');sr=24000
 if meta.get('final'):return meta
 raw=readwav(path);parts=[];rests=[];segments=meta['records'];t=meta['timing']
 for z in segments:
  chunk=raw[round(sr*z['start']):round(sr*z['end'])]
  q=quiet(chunk)
  intervals=[(int(x*240),int(y*240)) for x,y in spans(q) if x>3 and y<len(q)-3 and y-x>=22]
  if len(intervals)!=z['comma_count']:print('inspect',path,z['sentence'],intervals,z['comma_count'])
  # Preserve short natural pauses and both edges of longer ones.
  for l,r in intervals[::-1]:
   length=(r-l)/sr;target=.457 if length>.5 else .34 if length<.3 else length
   change=round((target-length)*sr)
   c=(l+r)//2
   if change<0:chunk=np.r_[chunk[:c+change//2],chunk[c+change//2-change:]]
   elif change>0:chunk=np.r_[chunk[:c],np.zeros(change),chunk[c:]]
  z['internal_pauses']=[round((y-x)*.01,3) for x,y in spans(quiet(chunk)) if x>3 and y<len(chunk)/240-3 and y-x>=22]
  parts.append(chunk)
  rest={'sentence':z['rest'],'paragraph':1.66,'transition':2.5,'formula':3.32,'finding':2.3}[z['kind']]
  rests.append(rest-.05)
 # Never change the pace of spoken audio. If needed extend a figure-reading break.
 length=.17+sum(len(x)/sr for x in parts)+sum(rests);missing=t['characters']*60/268-length
 if missing>0:
  for k,limit in [('sentence',1.09),('finding',2.84),('paragraph',1.9),('transition',2.82)]:
   for i,z in enumerate(segments):
    if z['kind']==k and missing>0:
     d=max(0,min(missing,limit-rests[i]));rests[i]+=d;missing-=d
  if missing>0:
   candidates=[i for i,z in enumerate(segments) if z['kind']=='sentence']
   for i in candidates[:2]:
    if missing>0:
     d=max(0,min(missing,2.18-rests[i]));rests[i]+=d;missing-=d;segments[i]['kind']='figure'
 out=[np.zeros(round(.17*sr))]
 for z,chunk,pause in zip(segments,parts,rests):
  z['start']=sum(map(len,out))/sr;z['end']=z['start']+len(chunk)/sr;z['rest']=round(pause+.05,3)
  out.extend([chunk,np.zeros(round(sr*pause))])
 signal=np.concatenate(out);amp=min(31500/np.max(abs(signal)),32768*10**(-25.6/20)/np.sqrt(np.mean(signal**2)))
 x=np.round(amp*signal).astype('<i2')
 with wave.open(str(path),'wb') as w:w.setparams((1,2,sr,0,'NONE','NONE'));w.writeframes(x.tobytes())
 duration=len(x)/sr;meta['final']=True
 t.update(audio_seconds=round(duration,5),advance_seconds=round(np.ceil((duration+.08)*10)/10,1),cpm=round(t['characters']*60/duration,1),peak=int(np.max(np.abs(x))),rms_dbfs=round(20*np.log10(np.sqrt(np.mean(x.astype(float)**2))/32768),2),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 p.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 return meta
def main():
 rows=[];recs=[];checks=[]
 for p in sorted((D/'audio').glob('slide_*.json')):
  m=process(p);t=m['timing'];rows.append(t);recs.extend(m['records']);pcm=readwav(p.with_suffix('.wav'));sr=24000
  for i,r in enumerate(m['records']):
   end=m['records'][i+1]['start'] if i+1<len(m['records']) else len(pcm)/sr
   tail=pcm[round(sr*r['end']):round(end*sr)];assert np.max(np.abs(tail))==0
   checks.append([t['slide'],i+1,r['kind'],round(len(tail)/sr,3),r['rate'],r['comma_count'],' '.join(map(str,r['internal_pauses']))])
 assert len(rows)==len(script())
 with (D/'slide_timings.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 with (D/'pause_audit.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.writer(f);w.writerow(['slide','sentence','boundary','inserted_pcm_silence_s','synthesis_rate','commas','internal_waveform_gaps_s']);w.writerows(checks)
 (D/'segments.json').write_text(json.dumps(recs,ensure_ascii=False,indent=2),encoding='utf-8')
 for k in ['cpm','rms_dbfs','audio_seconds','advance_seconds']:
  vals=[r[k] for r in rows];print(k,min(vals),max(vals),np.median(vals),round(sum(vals),2))
if __name__=='__main__':main()
