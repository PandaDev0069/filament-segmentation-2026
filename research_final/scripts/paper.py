"""Typeset the editable Japanese manuscript and export through Microsoft Word."""
from pathlib import Path as P
import re,sys,win32com.client
from docx import Document
from docx.shared import Mm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as align
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
root=P('research_final/papers').resolve();navy='123149';teal='00766E';grey='456076'
def setfont(r,sz=10.5,c=navy,b=False,face='Yu Gothic'):
 r.bold=b;r.font.name='Calibri';r.font.size=Pt(sz);r.font.color.rgb=RGBColor.from_string(c)
 r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),face)
 return r
def para(p,txt,size=10.5,c=navy,b=False,before=0,after=4,lead=16,side=align.JUSTIFY,face='Yu Mincho'):
 p.alignment=side;fmt=p.paragraph_format;fmt.line_spacing=Pt(lead);fmt.space_before=Pt(before);fmt.space_after=Pt(after)
 x=OxmlElement('w:snapToGrid');x.set(qn('w:val'),'0');p._p.get_or_add_pPr().append(x)
 return setfont(p.add_run(txt),size,c,b,face)
def write():
 doc=Document();s=doc.sections[0];s.page_width=Mm(210);s.page_height=Mm(297);s.left_margin=s.right_margin=Mm(21);s.top_margin=Mm(19);s.bottom_margin=Mm(19)
 s.header_distance=Mm(9);s.footer_distance=Mm(8)
 para(s.header.paragraphs[0],'太陽物理学・画像解析　　　　　　　　　　  MAGFiLO     /     太陽フィラメントの個体分割',9,teal,True,lead=13,face='Yu Gothic')
 f=s.footer.paragraphs[0];para(f,'実験履歴の再解析　　2026.12.14　　　　　　　　　　　　　　　研究報告　　　',9,grey,lead=13,side=align.RIGHT,face='Yu Gothic')
 field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
 chapter=(root/'filaments_ja.md').read_text(encoding='utf-8-sig').strip().split('\n---\n')
 for no,sec in enumerate(chapter):
  lines=[l.strip() for l in sec.splitlines() if l.strip()]
  i=0
  while i<len(lines):
   l=lines[i];i+=1
   if l.startswith('|'):
    values=[l]
    while i<len(lines) and lines[i].startswith('|'):values.append(lines[i]);i+=1
    rows=[l.strip('|').split('|') for l in values if not l.startswith('|--')]
    t=doc.add_table(rows=0,cols=len(rows[0]));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    widths={1:[54,23,38,21,32],5:[54,25,26,20,21,22],6:[47,34,22,22,43],8:[48,27,24,24,21,24]}.get(no,[168/len(rows[0])]*len(rows[0]))
    for j,v in enumerate(widths):t.columns[j].width=Mm(v)
    for idx,row in enumerate(rows):
     cells=t.add_row().cells
     for j,(cell,txt) in enumerate(zip(cells,row)):
      cell.width=Mm(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
      x=OxmlElement('w:shd');x.set(qn('w:fill'),navy if idx==0 else ('E3F3F0' if '選別あり' in row[0] else 'EEF3F7' if idx%2 else 'F8FAFC'));cell._tc.get_or_add_tcPr().append(x)
      para(cell.paragraphs[0],txt,9,'FFFFFF' if not idx else navy,not idx,1,1,15,align.LEFT if not j else align.CENTER,'Yu Gothic')
    continue
   p=doc.add_paragraph()
   if i==1 and no:p.paragraph_format.page_break_before=True
   if l.startswith('#'):
    lev=len(l.split()[0]);txt=l[lev:].strip();size={1:19.4,2:14.2,3:11.5}[lev]
    if no==0 and i==2:size=12.1
    para(p,txt,size,navy if lev==1 else teal,True,0 if i==1 else 6,5,1.58*size,align.LEFT,'Yu Gothic')
    ol=OxmlElement('w:outlineLvl');ol.set(qn('w:val'),str(max(0,lev-2)));p._p.get_or_add_pPr().append(ol)
   elif l.startswith('!['):
    cap,img=re.match(r'!\[(.*?)\]\((.*?)\)',l).groups()
    p.alignment=align.CENTER;p.paragraph_format.space_before=Pt(5);p.paragraph_format.space_after=Pt(1)
    p.add_run().add_picture(str(root/img),width=Mm(149 if no==7 else 161))
    para(doc.add_paragraph(),cap,9,grey,False,0,7,13,align.LEFT,'Yu Gothic')
   elif l.startswith(('表1','表2','表3','キーワード','研究報告')):para(p,l,9.1,grey,False,4,7,14,align.LEFT,'Yu Gothic')
   elif l.startswith('['):para(p,l,9.5,navy,False,1,2,12.6,align.LEFT,'Yu Gothic')
   elif l.startswith('**'):para(p,l.strip('*'),12,teal,True,5,5,20,align.CENTER,'Yu Gothic')
   else:para(p,l,size=10.6,lead=18 if no in (0,2,4) else 16.5,after=6)
 doc.core_properties.title=chapter[0].splitlines()[0][2:];doc.core_properties.author='';doc.save(root/'filaments_ja.docx')
def export():
 app=win32com.client.DispatchEx('Word.Application');app.Visible=False;app.DisplayAlerts=0
 try:
  doc=app.Documents.Open(str(root/'filaments_ja.docx'),ReadOnly=True,AddToRecentFiles=False,Visible=False)
  doc.ExportAsFixedFormat(str(root/'filaments_ja.pdf'),17);doc.Close(False)
 finally:app.Quit()
 import pymupdf as pdf
 q=root.parent/'reports/qa/paper';q.mkdir(exist_ok=True,parents=True)
 with pdf.open(root/'filaments_ja.pdf') as d:
  for i,p in enumerate(d):
   print(i+1,len(p.get_text()),' | '.join(p.get_text().splitlines()[1:3])[:55],flush=True)
   p.get_pixmap(matrix=pdf.Matrix(1.4,1.4)).save(str(q/f'{i+1:02d}.png'))
if __name__=='__main__':write();export()
