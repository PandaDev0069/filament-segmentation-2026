from PIL import Image,ImageDraw
from pathlib import Path as P
import sys
d=P('research_final');q=d/'reports/qa';q.mkdir(exist_ok=True)
if sys.argv[1].startswith("../research_presentation"):q=P("research_presentation/revision_20261214/qa")
src=d/sys.argv[1];w,h,c,n=map(int,sys.argv[2:6]);files=sorted(src.glob('*.png'))
for j in range(0,len(files),c*n):
 sheet=Image.new('RGB',(w*c,(h+28)*n),'#dce6ed');draw=ImageDraw.Draw(sheet)
 for i,p in enumerate(files[j:j+c*n]):
  im=Image.open(p).convert('RGB');im.thumbnail((w-6,h-6));x=i%c*w;y=i//c*(h+28)
  sheet.paste(im,(x+3,y+3));draw.text((x+8,y+h),p.stem,fill='#133042')
 sheet.save(q/(src.name+str(1+j//(c*n))+'.jpg'),quality=93)
