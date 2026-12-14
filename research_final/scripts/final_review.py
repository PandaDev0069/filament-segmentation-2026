"""Check both published outputs, paper, scores, source links and scripts. No network."""
from pathlib import Path as P
import json,csv,hashlib,sys,zipfile,re
from urllib.parse import unquote,urlsplit
f=P('research_final');eng=P('research_presentation/revision_20261214')
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):
 with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
if 'english' in sys.argv:
 paths=sorted(p for p in eng.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts)
 (eng/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.relative_to(eng).as_posix()+'\n' for p in paths))
 for p in paths:
  if p.suffix=='.md':
   for match in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
    href=urlsplit(match)
    if not href.scheme and href.path:assert (p.parent/unquote(href.path)).exists(),(p,href.path)
 for line in (eng/'SHA256SUMS.txt').read_text().splitlines():
  h,k=line.split('  ',1);assert sha(eng/k)==h
 print('English index and links',len(paths))
a=f/'local_evaluation'
for p in [a/'weights.csv',a/'programs.csv']:
 rec=rows(p)
 for r in rec:assert sha(P(r['path']))==r['sha256'],r['path']
 print('Source digests verified',p.name,len(rec))
tests=rows(a/'results.csv');assert len(tests)==26
assert len(rows(a/'mask_equivalence.csv'))==1891
assert not any(r['equal']=='True' and not r['right'].isdigit() for r in rows(a/'mask_equivalence.csv'))
assert len(rows(a/'structure_recalculation.csv'))==1743
ri={r['id']:r for r in rows(f/'research_data/experiment_registry.csv')}
assert len(ri)==303
for k in ['H5','REPLAY','TREE']:
 z=next(r for r in rows(a/'hybrid_intervals.csv') if r['code']==k)
 assert abs(float(ri['LATE2_'+k]['pq'])-float(z['pq']))<1e-12
z=next(r for r in rows(a/'hybrid_intervals.csv') if r['code']=='H2')
assert abs(float(ri['H2']['pq'])-float(z['pq']))<1e-12
print('No duplicate late predictions by image and mask. Late scores',len(tests)+4)
if 'media' in sys.argv:
 import pymupdf as pdf
 from pptx import Presentation
 for base,name,count,hybrid in [(f/'presentations','research_presentation_ja',42,38),(eng,'research_presentation',35,30)]:
  with pdf.open(base/(name+'.pdf')) as doc:assert len(doc)==count
  deck=Presentation(base/(name+'.pptx'))
  for i,s in enumerate(deck.slides,1):
   text='\n'.join(c.text for t in s.shapes if t.has_table for r in t.table.rows for c in r.cells)
   assert '…' not in text,i
   if i==hybrid:
    for k in ['H5','REPLAY','TREE']:
     row=ri['LATE2_'+k];assert f"{float(row['pq']):.4f}\n{row['public']}\n{row['private']}" in text
  print('Published hybrid score match',name)
 for p in [*eng.glob('*.md'),*f.glob('papers/*.md'),f/'narration/narration_script_ja.md']:
  assert not any(v in p.read_text(encoding='utf8') for v in ['W8FTP','W8GTP','HYBRID_TABLE','TODO:']),p
 assert all(k in (f/'papers/filaments_ja.md').read_text() for k in ['0.2502','0.3437','0.3403','59817890','57290784','0.4245','0.4344'])

