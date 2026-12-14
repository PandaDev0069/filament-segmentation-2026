"""Audit native Office renders, hashes, aspect ratios, ROIs, notes, audio and captions."""
import zipfile,io,json,sys,hashlib,re,wave,statistics as st,collections,csv
from voice import script
from pathlib import Path as P
from PIL import Image,ImageChops
import pymupdf
from pptx import Presentation
from docx import Document
from xml.etree import ElementTree as E
base=P('research_final');na=base/'narration';pd=base/'presentations';qa=base/'reports/qa';rd=base/'research_data'
def sha(b):return hashlib.sha256(b).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
times=table(na/'slide_timings.csv');ns=script();assert len(ns)==len(times)==42
report=[];vis=js(rd/'roi_panels.json')
for d in vis:
 p=P(d['source']);x,y,l=d['x'],d['y'],d['side']
 assert sha(p.read_bytes())==d['source_sha256']
 with Image.open(p) as src,Image.open(base/'figures/atlas'/(d['image']+'.png')) as full:
  assert src.size==full.size==(2048,2048) and not ImageChops.difference(src.convert('L'),full).getbbox()
  assert min(x,y)>=0 and max(x,y)+l<=2048
  for panel in d['panels']:
   path=base/'figures/atlas'/(panel['key']+'.png')
   assert sha(path.read_bytes())==panel['sha256']
   with Image.open(path) as f:
    assert f.size==((2048,2048) if d['slide']==11 else (l,l))
    if panel['panel']=='raw':
     gt=full.crop((x,y,x+l,y+l))
     if d['slide'] in [18,19]:gt=gt.point(lambda q:round(max(0,min(255,(q-96)*255/59))))
     assert not ImageChops.difference(gt,f).getbbox()
a=pd/'research_presentation_ja.pptx';b=pd/'research_presentation_narrated_ja.pptx'
for path in [a,b]:
 assert js(qa/(path.stem+'.json'))==[]
 p=Presentation(path);assert len(p.slides)==len(ns) and abs(p.slide_width/p.slide_height-16/9)<1e-6
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  for n,title,notes in ns:
   sl=p.slides[n-1];row=times[n-1];assert int(row['slide'])==n
   assert sl.notes_slide.notes_text_frame.text.strip().replace('\r','\n')==notes
   if n>1:assert title in [s.text for s in sl.shapes if s.has_text_frame],(n,title)
   frames=[r for r in vis if r['slide']==n];shapes=[s for s in sl.shapes if s.shape_type==13]
   for s in shapes:
    w,h=s.image.size;assert abs(s.width/s.height-w/h)<.004,(n,s.name)
    assert max(abs(v) for v in [s.crop_left,s.crop_top,s.crop_right,s.crop_bottom])<.00001,(n,s.name)
   if frames:
    for f in frames:
     for r in f['panels']:
      src=[s for s in shapes if s.name=='図　atlas/'+r['key']]
      assert len(src)==1,(n,r, [s.name for s in shapes])
      with Image.open(io.BytesIO(src[0].image.blob)) as art, Image.open(base/'figures/atlas'/(r['key']+'.png')) as ref:
       assert not ImageChops.difference(art.convert('RGB'),ref.convert('RGB')).getbbox()
    if n not in [11,14]:
     pic=shapes[0];assert pic.image.size==(2048,2048)
     for f in frames:
      x,y,w=f['x'],f['y'],f['side']
      boxes=[s for s in sl.shapes if s.name.startswith('拡大範囲 '+str(f['index']))]
      assert boxes,(n,f['index'])
      for shape in boxes:
       actual=[2048*t/pic.width for t in (shape.left-pic.left,shape.top-pic.top,shape.width,shape.height)]
       assert max(abs(t-s) for t,s in zip(actual,[x,y,w,w]))<.08,(n,actual)
   if path==a:continue
   raw=(na/f'audio/slide_{n:02d}.wav').read_bytes();assert sha(raw)==row['sha256']
   data=js(na/f'audio/slide_{n:02d}.json');assert data['hash']==sha(notes.encode()) and data['final']
   assert ''.join(r['text'] for r in data['records'])==notes.replace('\n','')
   with wave.open(io.BytesIO(raw),'rb') as wav:sec=wav.getnframes()/wav.getframerate()
   tm=float(row['advance_seconds']);assert .07<=tm-sec<=.181 and abs(float(row['audio_seconds'])-sec)<.00001
   pathrel=E.fromstring(z.read(f'ppt/slides/_rels/slide{n}.xml.rels'));tracks=[r.attrib['Target'] for r in pathrel if r.attrib['Type'].endswith('/audio')]
   assert len(tracks)==1 and z.read('ppt/'+tracks[0].removeprefix('../'))==raw
   xml=z.read(f'ppt/slides/slide{n}.xml').decode()
   assert 'cmd="playFrom(0.0)"' in xml and 'nodeType="withEffect"' in xml and 'evt="onBegin" delay="0"' in xml
   adv={int(t) for t in re.findall('advTm="([0-9]+)"',xml)};assert adv=={round(tm*1000)},(n,adv,tm)
   with Image.open(qa/f'slides/{n:02d}.png') as first,Image.open(qa/f'narrated/{n:02d}.png') as other:
    assert first.size==other.size==(1600,900)
    diff=ImageChops.difference(first.convert('RGB'),other.convert('RGB')).getbbox()
    assert diff is None,(n,diff)
   tr=js(base/f'reports/asr/slide_{n:02d}.json');assert tr['hash']==row['sha256']
   report.append(dict(slide=n,pictures=len(shapes),roi=len(frames),text_fit=True,notes=True,media_identical=True,auto_play=True,advance_ms=adv.pop(),render_identical=True,asr_similarity=tr['similarity']))
print('PPTX',len(report),'images',sum(r['pictures'] for r in report),'ASR min, avg',min(r['asr_similarity'] for r in report),st.mean(r['asr_similarity'] for r in report))
with (qa/'slide_audit.csv').open('w',encoding='utf-8-sig',newline='') as fp:
 wr=csv.DictWriter(fp,list(report[0]));wr.writeheader();wr.writerows(report)
with pymupdf.open(a.with_suffix('.pdf')) as doc:assert len(doc)==len(ns) and all(p.get_text().strip() for p in doc)
docfile=base/'papers/filaments_ja.docx';doc=Document(docfile)
assert len(doc.tables)==4 and len(doc.inline_shapes)==7
with pymupdf.open(docfile.with_suffix('.pdf')) as doc:
 assert len(doc)==10 and all(len(p.get_text())>600 for p in doc)
 assert 'Yuan' in doc[2].get_text() and 'Yuan' in doc[-1].get_text()
print('PDF and Word pass')
pauses=table(na/'pause_audit.csv')
slots=[float(q) for row in pauses for q in row['internal_waveform_gaps_s'].split()]
assert len(slots)==sum(int(r['commas']) for r in pauses)
vtt=a.with_suffix('.vtt').read_text(encoding='utf-8')
assert vtt.count('-->')==len(pauses) and all(r['text'] in vtt for r in js(na/'segments.json'))
print('Sentences',len(pauses),'comma gaps',len(slots),min(slots),max(slots))
for b in sorted(set(r['boundary'] for r in pauses)):
 u=[float(r['inserted_pcm_silence_s']) for r in pauses if r['boundary']==b];print(b,len(u),min(u),max(u))
print('characters',sum(int(r['characters']) for r in times),'s',sum(float(r['advance_seconds']) for r in times),'cpm',min(float(r['cpm']) for r in times),max(float(r['cpm']) for r in times))
print('synthesis rate',min(float(r['synthesis_rate']) for r in pauses),max(float(r['synthesis_rate']) for r in pauses))
movie=js(qa/'movie.json');assert len(movie)==len(ns) and all(r['frames']==round(float(t['advance_seconds'])*10) and r['pcm_correlation']>.975 and r['max_frame_error']<4 for r,t in zip(movie,times))

