"""Native render, media insertion, auto-start and advance, hidden PowerPoint windows."""
from pathlib import Path as P
from voice import script
import win32com.client,sys,csv,json,time,hashlib
base=P('research_final').resolve();pd=base/'presentations';qa=base/'reports/qa'
name='research_presentation_ja';audio='research_presentation_narrated_ja';na=base/'narration'
if 'english' in sys.argv:
 from english_voice import base as english,script
 name="research_presentation";audio="research_presentation_narrated"
 qa=english/"qa";pd=na=english
desktop=win32com.client.Dispatch('PowerPoint.Application')
def render(key):
 d=qa/('slides' if key==name else 'narrated');d.mkdir(exist_ok=True,parents=True)
 p=desktop.Presentations.Open(str(pd/f'{key}.pptx'),-1,0,0)
 checks=[]
 try:
  assert p.Slides.Count==len(script())
  for n,title,notes in script():
   sl=p.Slides(n)
   sl.Export(str(d/f'{n:02d}.png'),'PNG',1600,900)
   assert sl.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text.replace('\r','\n').strip()==notes
   for z in sl.Shapes:
    if z.Type==16:continue
    shapes=[z] if not z.HasTable else [z.Table.Cell(i,j).Shape for i in range(1,z.Table.Rows.Count+1) for j in range(1,z.Table.Columns.Count+1)]
    for c in shapes:
     if not c.HasTextFrame or not c.TextFrame2.HasText:continue
     a=c.TextFrame2.TextRange
     if a.BoundHeight>c.Height+2 or a.BoundWidth>c.Width+2 or a.BoundLeft<0 or a.BoundLeft+a.BoundWidth>961 or a.BoundTop+a.BoundHeight>541:
      checks.append([n,a.Text[:21],round(a.BoundWidth,1),round(c.Width,1),round(a.BoundHeight,1),round(c.Height,1)])
  if key==name:p.SaveCopyAs(str(pd/(name+'.pdf')),32)
  print('render',key,len(checks),checks[:12],flush=True)
 finally:p.Close()
 (qa/(key+'.json')).write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
def insert():
 p=desktop.Presentations.Open(str(pd/f'{name}.pptx'),-1,0,0)
 timing=list(csv.DictReader((na/'slide_timings.csv').open(encoding='utf-8-sig')))
 try:
  assert len(timing)==p.Slides.Count
  p.SlideShowSettings.AdvanceMode=2;p.SlideShowSettings.ShowWithNarration=-1;p.SlideShowSettings.ShowMediaControls=0
  for row in timing:
   i=int(row['slide']);s=p.Slides(i);path=na/f'audio/slide_{i:02d}.wav'
   assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
   media=s.Shapes.AddMediaObject2(str(path),0,-1,-36,-36,18,18)
   media.Left=media.Top=-36;media.Width=media.Height=16;media.Name=('English narration ' if 'english' in sys.argv else '日本語ナレーション ')+f'{i:02d}'
   media.AnimationSettings.PlaySettings.HideWhileNotPlaying=-1
   assert media.MediaType==2
   seq=s.TimeLine.MainSequence
   for j in range(seq.Count,0,-1):seq.Item(j).Delete()
   for j in range(s.TimeLine.InteractiveSequences.Count,0,-1):s.TimeLine.InteractiveSequences.Item(j).Delete()
   e=seq.AddEffect(media,83,0,2);e.Timing.TriggerDelayTime=0
   assert e.EffectType==83 and e.Timing.TriggerType==2
   tr=s.SlideShowTransition;tr.AdvanceOnClick=-1;tr.AdvanceOnTime=-1;tr.AdvanceTime=float(row['advance_seconds'])
   assert abs(media.MediaFormat.Length/1000-float(row['audio_seconds']))<.08
  p.SaveCopyAs(str(pd/(audio+'.pptx')),24)
 finally:p.Close()
if __name__=='__main__':
 if 'static' in sys.argv:render(name)
 if 'narrated' in sys.argv:insert();render(audio)

