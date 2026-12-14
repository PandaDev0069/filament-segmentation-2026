"""Local VOICEVOX Core, style 11. Audio is never stretched to fit slides."""
import sys,os,io,wave,hashlib,csv,re,json,tempfile
from pathlib import Path as P
import numpy as np
T=P(os.getenv('FILAMENT_MEDIA',str(P(tempfile.gettempdir())/'filament-research-62820')))
sys.path.insert(0,str(T/'voicevox-python'))
D=P('research_final/narration')
def script():
 entries=[]
 for block in (D/'narration_script_ja.md').read_text(encoding='utf-8-sig').split('## ')[1:]:
  title,notes=block.strip().split('\n',1);num,title=title.split('　',1)
  entries.append((int(num),title,notes.strip()))
 return entries
dictionary={'Hα 線':'エイチアルファせん','Dice':'ダイス','IoU':'アイオーユー','U-Net':'ユーネット','PQ':'ピーキュー','第九エポック':'だいきゅうエポック','三十七枚':'さんじゅうななまい','百四十五枚':'ひゃくよんじゅうごまい','九十三枚':'きゅうじゅうさんまい','二千四十八画素':'にせんよんじゅうはちがそ','一対一':'いったいいち','太陽面':'たいようめん','誤検出':'ごけんしゅつ','切り出し':'きりだし','勾配':'こうばい','百八十枚':'ひゃくはちじゅうまい','中心線':'ちゅうしんせん','個体分割':'こたいぶんかつ','観測日':'かんそくび','再標本化':'さいひょうほんか'}
dictionary.update({'二千四十八画素':'ニセンヨンジュウハチガソ','三十七枚':'サンジュウナナマイ','重なり':'かさなり','しきい値':'シキイチ','数値':'スウチ','値':'アタイ','中心と縁':'中心とフチ','零点二五':'レーテンニゴ','零点二八':'レーテンニハチ','誤検出':'ゴケンシュツ','同じ観測日':'オナジカンソクビ','上段':'ジョウダン','下段':'ゲダン'})
dictionary.update({'SQ':'エスキュー','RQ':'アールキュー','朱色':'シュイロ','縁の近く':'フチのチカク','縁では':'フチでは','太陽の縁':'タイヨウノフチ','二値':'ニチ','中央値':'チュウオウチ','一か所':'イッカショ','一件':'イッケン','二十一件':'ニジュウイッケン','九件':'キュウケン','三回':'サンカイ','三色':'サンショク','三番':'サンバン','二倍':'ニバイ','幅が四':'ハバガヨン','幅が八':'ハバガハチ','右端':'ミギハシ','左端':'ヒダリハシ','七割':'ナナワリ','一つ前':'ヒトツマエ','一致度':'イッチド','三つ':'ミッツ','再現率':'サイゲンリツ','適合率':'テキゴウリツ','全面画像':'ゼンメンガゾウ','一枚':'イチマイ','三枚':'サンマイ','一対一':'イッタイイチ'})
dictionary.update({'三次の曲面':'サンジノキョクメン','博士論文':'ハクシロンブン','第二章':'ダイニショウ','太陽の縁から':'タイヨウノフチカラ','古典的な処理':'コテンテキナショリ'})
def spoken(t):
 for k in sorted(dictionary,key=len,reverse=True):t=t.replace(k,dictionary[k])
 return t.replace(' ','')
def spans(q):
 return list(zip(*[iter(np.flatnonzero(np.diff(np.r_[False,q,False].astype(int))))]*2))
def voice():
 from voicevox_core.blocking import Onnxruntime,OpenJtalk,Synthesizer,VoiceModelFile
 v=T/'voicevox-core'
 s=Synthesizer(Onnxruntime.load_once(filename=str(next(v.rglob('voicevox_onnxruntime.dll')))),OpenJtalk(str(next((v/'dict').glob('open_jtalk*')))),acceleration_mode='CPU',cpu_num_threads=5)
 with VoiceModelFile.open(str(v/'models/vvms/4.vvm')) as model:s.load_voice_model(model)
 (D/'pronunciation_dictionary.md').write_text('# 日本語音声の読み方\n\nVOICEVOX:玄野武宏（ノーマル、スタイル11）。本文の数は読み上げ用に漢数字で表記した。数式は意味のまとまりに分けて説明する。\n\n|表記|読み|\n|---|---|\n'+''.join(f'|{k}|{v}|\n' for k,v in dictionary.items())+'\n通常文の句点、段落、注目点、数式、スライド末尾で間を変える。末尾に含む無音を再び加算しない。詳細は segments.json と slide_timings.csv に記録した。',encoding='utf-8')
 records=[];timings=[]
 for n,title,notes in script():
  dest=D/f'audio/slide_{n:02d}.wav';met=dest.with_suffix('.json')
  h=hashlib.sha256(notes.encode()).hexdigest()
  cached=json.loads(met.read_text(encoding='utf-8')) if met.exists() else {}
  if dest.exists() and cached.get('hash')==h and all(spoken(r['text'])==r['reading'] for r in cached['records']):
   cached=json.loads(met.read_text(encoding='utf-8'));timings.append(cached['timing']);records.extend(cached['records']);continue
  sentences=[q for q in re.findall(r'[^。！？]+[。！？]',notes)];chunks=[np.zeros(4200)];segments=[]
  for i,raw in enumerate(sentences):
   t=spoken(raw.strip());last=i+1==len(sentences)
   existing=next((a for a in cached.get('records',[]) if a['reading']==t and a['sentence']==i+1 and a['text']==raw.strip() and not cached.get('final')),None)
   if existing and dest.is_file():
    with wave.open(str(dest),'rb') as old:
     sr=old.getframerate();old.setpos(round(existing['start']*sr));clip=np.frombuffer(old.readframes(round((existing['end']-existing['start'])*sr)),dtype='<i2').astype('float32')
     clip=clip/float(cached.get('gain',1.))
     start=sum(len(x) for x in chunks)/sr
     segments.append(dict(existing,start=start,end=start+len(clip)/sr))
     chunks.extend([clip,np.zeros(round(sr*(existing['rest']-.05)))])
    continue
   q=s.create_audio_query(t,11)
   math=(n,i+1) in [(5,4),(6,5),(7,2),(7,5)];key=(n in (3,4,5,6,7,11,12,13,14,16,18,19,20,22,24,25,26,29,30) and i==2 and not math) or (n,i+1) in [(1,3),(2,4),(8,4),(9,4),(10,3),(15,4),(17,5),(21,5),(23,5),(27,4),(28,4),(29,4),(31,3)]
   para=not last and '\n' in sentences[i+1]
   speed=.744 if math else (.78 if key else (.807 if n in (2,5,6,7,11,12,13,14,16,22,23,27,28) else .832))+(.006*((i+n)%3-1))
   q.speed_scale=speed;q.intonation_scale=1.1 if key else 1.045 if last else 1.07;q.pitch_scale=.006 if key else -.009 if last else 0.
   q.pre_phoneme_length=.075;q.post_phoneme_length=.105
   q.pause_length=.335
   buf=s.synthesis(q,11)
   with wave.open(io.BytesIO(buf),'rb') as w:
    sr=w.getframerate();assert sr==24000 and w.getnchannels()==1 and w.getsampwidth()==2
    a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')
   b=sr//100;power=np.sqrt(np.mean(a[:len(a)//b*b].reshape(-1,b)**2,axis=1));idx=np.flatnonzero(power>95)
   pauses=[(int(y-x)/100) for x,y in spans(power<95) if x>idx[0] and y<idx[-1] and y-x>=22]
   clip=a[max(0,(idx[0]-3)*b):min(len(a),(idx[-1]+4)*b)]
   if cached and 'gain' not in cached:clip=clip*min(30200/np.max(np.abs(clip)),(32768*10**(cached['timing']['rms_dbfs']/20)*1.12)/np.sqrt(np.mean(clip**2)))
   wait=2.45 if last else 3.22 if math else 2.18 if key else 1.68 if para else .89+.04*((n+i)%4)
   start=sum(len(x) for x in chunks)/sr
   segments.append(dict(slide=n,sentence=i+1,text=raw.strip(),reading=t,rate=speed,start=start,end=start+len(clip)/sr,rest=wait,kind='transition' if last else 'formula' if math else 'finding' if key else 'paragraph' if para else 'sentence',comma_count=t.count('、'),internal_pauses=pauses))
   chunks.extend([clip,np.zeros(round(sr*(wait-.05)))])
  data=np.concatenate(chunks)
  rms=np.sqrt(np.mean(data**2));scale=min(2850/rms,30200/np.max(abs(data)))
  data=(scale*data).round().astype('<i2')
  with wave.open(str(dest),'wb') as w:w.setparams((1,2,sr,0,'NONE','NONE'));w.writeframes(data.tobytes())
  count=len(re.sub(r'\s','',notes));duration=len(data)/sr
  timing=dict(slide=n,title=title,characters=count,audio_seconds=round(duration,5),advance_seconds=round(np.ceil((duration+.08)*10)/10,1),cpm=round(60*count/duration,1),peak=int(np.max(np.abs(data))),rms_dbfs=round(20*np.log10(np.sqrt(np.mean(data.astype(float)**2))/32768),2),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
  met.write_text(json.dumps(dict(hash=h,timing=timing,gain=float(scale),records=segments),ensure_ascii=False),encoding='utf-8')
  print(n,round(duration,1),timing['cpm'],timing['rms_dbfs'],flush=True)
  records.extend(segments);timings.append(timing)
 with (D/'slide_timings.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,list(timings[0]));w.writeheader();w.writerows(timings)
 (D/'segments.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
if __name__=='__main__':voice()

