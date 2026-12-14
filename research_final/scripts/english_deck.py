"""Native editable English slides with English speaker notes. python 3.14."""
from english_voice import script,base as english
from pathlib import Path as P
import csv,json
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR,MSO_AUTO_SIZE
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image
base=P('research_final');fig=english/'figures';out=english
navy='102D42';ink='17364C';teal='00786E';blue='3568A4';rust='AE4427';gray='526B7D';mint='DEEFEC';soft='EFF4F7';white='FFFFFF';lt='B2DAD9'
ppt=Presentation();ppt.slide_width=Pt(960);ppt.slide_height=Pt(540);ppt.core_properties.title='Counting solar filaments in full-disk H-alpha observations'
ppt.core_properties.author=''
notes=script();rgb=RGBColor.from_string
def data(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
reg={r['id']:r for r in data(base/'research_data/experiment_registry.csv')}
def val(k,col='pq',n=4):return f'{float(reg[k][col]):.{n}f}'
def fill(shape,c):
 shape.fill.solid();shape.fill.fore_color.rgb=rgb(c)
def block(x,y,w,h,c):
 b=sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h));b.line.fill.background();fill(b,c);b.shadow.inherit=False;return b
def typeface(p,txt,sz,c,bold=False,align='L'):
 p.alignment={'L':PP_ALIGN.LEFT,'C':PP_ALIGN.CENTER,'R':PP_ALIGN.RIGHT}[align];p.space_after=Pt(0);p.space_before=Pt(0);p.line_spacing=1.03
 r=p.add_run();r.text=txt;r.font.size=Pt(sz);r.font.name='Aptos';r.font.bold=bold;r.font.color.rgb=rgb(c)
 rp=r._r.get_or_add_rPr();rp.set('lang','en-US');ea=OxmlElement('a:ea');ea.set('typeface','Aptos');rp.append(ea)
def txt(x,y,w,h,t,sz=18,c=ink,b=False,align='L',name=None):
 z=sl.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h));z.name=name or t[:25];a=z.text_frame
 a.word_wrap=False;a.auto_size=MSO_AUTO_SIZE.NONE;a.margin_left=a.margin_right=a.margin_top=a.margin_bottom=0;a.vertical_anchor=MSO_ANCHOR.MIDDLE
 for i,line in enumerate(t.split('\n')):typeface(a.add_paragraph() if i else a.paragraphs[0],line,sz,c,b,align)
 return z
def picture(key,x,y,w,h):
 path=fig/(key+'.png')
 with Image.open(path) as im:ratio=im.width/im.height
 tw=min(w,h*ratio);th=tw/ratio
 sh=sl.shapes.add_picture(str(path),Pt(x+(w-tw)/2),Pt(y+(h-th)/2),Pt(tw),Pt(th));sh.name='Figure '+key
def table(x,y,widths,rows,rh=43,sz=16,highlight=()):
 box=sl.shapes.add_table(len(rows),len(widths),Pt(x),Pt(y),Pt(sum(widths)),Pt(len(rows)*rh));tb=box.table;tb.first_row=False;tb.horz_banding=False
 for j,w in enumerate(widths):tb.columns[j].width=Pt(w)
 for i,row in enumerate(rows):
  tb.rows[i].height=Pt(rh)
  for j,s in enumerate(row):
   ce=tb.cell(i,j);ce.margin_left=Pt(8);ce.margin_right=Pt(8);ce.margin_top=ce.margin_bottom=0;ce.vertical_anchor=MSO_ANCHOR.MIDDLE
   ce.text_frame.word_wrap=False;fill(ce,navy if i==0 else mint if i in highlight else soft if i%2 else 'F8FAFB')
   typeface(ce.text_frame.paragraphs[0],str(s),sz-1 if i==0 else sz,white if not i else teal if i in highlight else ink,i==0 or i in highlight,'L' if not j else 'C')
   for pos in ('L','R','T','B'):
    line=OxmlElement('a:ln'+pos);line.set('w','8500');a=OxmlElement('a:solidFill');b=OxmlElement('a:srgbClr');b.set('val','FFFFFF');a.append(b);line.append(a);ce._tc.get_or_add_tcPr().append(line)
def slide(n,kicker,src):
 global sl
 assert n==len(ppt.slides)+1
 ix,title,text=notes[n-1];assert n==ix;sl=ppt.slides.add_slide(ppt.slide_layouts[6]);sl.notes_slide.notes_text_frame.text=text
 sl.background.fill.solid();sl.background.fill.fore_color.rgb=rgb(white if n!=1 else navy)
 if n==1:return
 block(42,26,28,4,teal);txt(80,15,600,25,kicker,12,teal,True);txt(42,44,884,55,title,29 if len(title)<53 else 26,navy,True)
 block(42,498,876,1,'CFDCE1');txt(42,503,831,27,src,10.8,gray);txt(864,503,54,27,f'{n:02} / {len(notes)}',11,teal,True,'R')
def takeaway(t,sz=17,c=teal):
 block(42,438,4,40,c);txt(57,433,858,50,t,sz,c,True)
def metric(x,y,w,m,label,c=teal,sz=33):
 txt(x,y,w,56,m,sz,c,True);txt(x,y+57,w,30,label,15,gray)
def note(x,y,w,a,b,c=teal):
 txt(x,y,w,33,a,19,c,True);txt(x,y+38,w,64,b,16,ink)
import shutil,sys
from pptx.enum.shapes import MSO_CONNECTOR
atlas=json.loads((base/'research_data/roi_panels.json').read_text())
def photo(k,x,y,w):
 path=fig/'atlas'/(k+'.png');path.parent.mkdir(exist_ok=True)
 if not path.exists() or path.read_bytes()!=(base/'figures/atlas'/path.name).read_bytes():shutil.copyfile(base/'figures/atlas'/path.name,path)
 picture('atlas/'+k,x,y,w,w)
def marks(r,x,y,w,i=None):
 fx=x+w*r['x']/2048;fy=y+w*r['y']/2048;q=w*r['side']/2048
 for color,sw in [('1F2D32',3),('FFDC27',1.9)]:
  z=sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(fx),Pt(fy),Pt(q),Pt(q));z.fill.background();z.line.color.rgb=rgb(color);z.line.width=Pt(sw);z.shadow.inherit=False;z.name='ROI '+str(r['index'])
 if i:
  a=fx-16 if i!=2 else fx+q+1;block(a,fy,15,16,'FFDC27');txt(a,fy,15,16,str(i),11,ink,True,'C')
 else:
  line=sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(fx+q),Pt(fy+q*.5),Pt(x+w+17),Pt(y+w/2));line.line.width=Pt(1.5);line.line.color.rgb=rgb('FFDC27');line.shadow.inherit=False
  txt(x+w+11,y+w/2-18,22,36,'›',30,teal,True,'C')
def label(x,y,w,text,sz=16,c=ink):txt(x,y,w,28,text,sz,c,True,'C')
def roi(i,j,kicker,labels,caps,line,legend='',bad=False,ref=''):
 r=next(v for v in atlas if v['slide']==j)
 tag='test, no labels' if j==30 else 'annotation '+r['view'].split('-')[0]
 slide(i,kicker,'MAGFiLO    /    '+r['image']+'    /    '+tag+'    /    '+ref)
 size,y,x0,gap=(208,141,281,217) if len(labels)==3 else (264,123,359,289)
 label(43,y-34,size,'Full disk');photo(r['raw'],43,y,size);marks(r,43,y,size)
 for h,(panel,lab) in enumerate(zip(r['panels'],labels)):
  x=x0+gap*h;label(x,y-34,size,lab);photo(panel['key'],x,y,size)
  txt(x,y+size+1,size,31,caps[h],14.7,gray,False,'C')
 txt(43,y+size+1,size,31,str(r['side'])+' px per side',14.7,gray,False,'C')
 if legend=='error':
  for x,col,lab in [(46,'00CA83','Overlap'),(303,'F95227','Prediction only'),(612,'2179FC','Reference only')]:
   block(x,396,14,14,col);txt(x+24,385,230,34,lab,15,ink,True)
 elif legend:txt(42,385,875,34,legend,15,gray,False,'C')
 takeaway(line,16.4,rust if bad else teal)
def rowscore(k):
 return [reg[k]['public'],reg[k]['private']]
def refs():
 slide(len(notes),'REFERENCES     /     RESEARCH RECORD','References and links in references.bib    •    English audio synthesized locally with Piper, Lessac medium')
 for i,(title,body) in enumerate([('[1]  Ahmadzadeh et al.   2024','MAGFiLO annotations   •   Scientific Data'),('[2]  Ronneberger et al.   2015','U-Net   •   MICCAI'),('[3]  Kirillov et al.   2019','Panoptic Segmentation   •   CVPR'),('[4]  Shit et al.   2021','clDice   •   CVPR'),('[5]  Ravi et al.   2024','SAM 2   •   arXiv 2408.00714'),('[6]  Kaggle   2026','Solar Filament Segmentation Challenge'),('[7]  Ahmadzadeh   2026','Self Evaluation Notebook   •   version 6'),('[8]  Yuan   2011','NJIT dissertation   •   chapter 2, pp. 24–36'),('Research archive','See evidence_index.md and research_summary.md')]):
  x=44+457*(i//5);y=112+71*(i%5)
  txt(x,y,429,34,title,17,navy,True);txt(x,y+31,435,29,body,14.6,gray)
 block(477,119,1,330,'C6D7E1')
slide(1,'','')
shutil.copyfile(base/'figures/disk.png',fig/'disk.png')
picture('disk',505,44,439,439)
txt(50,40,450,30,'SOLAR PHYSICS     /     IMAGE ANALYSIS',15,lt,True)
block(50,110,62,4,'5BD0BC')
txt(48,132,482,124,'Counting solar\nfilaments',47,white,True)
txt(50,272,450,90,'Instance segmentation in full-disk\nH-alpha observations',23,lt,True)
txt(50,415,460,32,'MAGFiLO 1.0    /    14 December 2026',17,white)
txt(50,491,853,30,'20110914063134Lh    •    False color for display [1, 6]                                     Narrated with Piper    /    Lessac',12,lt)
slide(2,'ABSTRACT     /     RESEARCH QUESTION','Each point represents one validation image. Paired differences use the same annotation records for both methods.')
picture('discordance',42,110,524,302)
metric(610,124,265,'37 of 145','Better Dice, lower PQ',rust,30)
metric(610,247,265,'92 of 145','Higher instance PQ',teal,30)
takeaway('Can we reduce false detections while preserving each separate structure?')
slide(3,'BACKGROUND     /     MAGFiLO','[1, 6]    Competition distribution. Annotations and instances counted directly from the supplied training records.')
for x,m,l in [(47,'707','Labeled images'),(273,'1,154','Annotation records'),(503,'8,199','Reference masks'),(730,'180','Test images')]:metric(x,100,208,m,l,sz=30)
picture('dataset',44,202,873,212);takeaway('Average across observers first, then give each image equal weight.')
roi(4,3,'OBSERVATIONS     /     MORPHOLOGY',['Original detail','Reference overlay'],['Native grayscale','Cyan marks the filament'],'The width and curvature change along a single filament.',ref='Unrotated native grid [1, 6]')
roi(5,4,'OBSERVATIONS     /     ANNOTATOR VARIATION',['Original detail','Observer A','Observer B'],['Same crop','267 pixels','452 pixels'],'The two masks differ in area by 185 pixels. We use observer A in the next example.',ref='Second observer 050101 [1, 6]')
roi(6,5,'MEASUREMENT     /     INTERSECTION OVER UNION AND DICE',['Reference','Prediction','Pixel agreement'],['267 pixels','571 pixels','264 shared pixels'],'IoU = 264 / 574 = 0.460                    Dice = 2 × 264 / (267 + 571) = 0.630','error',ref='W4F    •    307 extra and 3 missed pixels')
slide(7,'MEASUREMENT     /     PANOPTIC QUALITY','[3, 7]    20121007131134Ch   •   050103   •   W4F   •   Strict IoU > 0.5   •   One-to-one assignment. Values use unrounded IoUs.')
group=[r for r in atlas if r['slide']==6]
photo(group[0]['raw'],42,119,208)
for i,r in enumerate(group):
 marks(r,42,119,208,i+1);photo(r['panels'][0]['key'],279+217*i,119,208)
 label(279+217*i,330,208,['1    0.746','2    0.666','3    0.460  •  missed'][i],16,teal if i<2 else rust)
label(42,330,208,'Three references')
txt(44,374,879,46,'Precision = 2 / 3        Recall = 2 / 3        SQ = 0.7061        RQ = 0.6667',18,ink,True,'C')
takeaway('PQ = SQ × RQ = 0.4708         Two matches, one extra prediction, one missed reference.')
slide(8,'DEVELOPMENT     /     SEPTEMBER TO DECEMBER 2026','Git histories and experiment timeline    •    Dates reflect the archived runs and working records.')
for j,(day,route,target) in enumerate([('30 Sep','First submission','Check the baseline and mask format'),('16 Oct','Full-disk U-Net','Measure components on a complete observation'),('03 Nov','Detector reports','Compare five variants on the same 72 images'),('09 Nov','Hybrid refinement','Test candidate crops and assembly rules'),('26 Nov','Normalized inputs','Link a compact network to the original filters'),('14 Dec','Local follow-up','Finish interrupted training and score frozen models')]):
 y=109+51*j;block(47,y+7,6,33,blue if j<3 else teal);txt(69,y,95,46,day,16,gray);txt(177,y,241,46,route,17,navy,True);txt(434,y,495,46,target,16,ink)
takeaway('The analysis moved from pixel extraction to deciding which regions belong together.')
slide(9,'EXPERIMENTAL DESIGN     /     PARTITIONS','Registry    •    Y9, Y10, Y12, H2, H3, U and E1–E6. The local validation set was reused for several decisions.')
table(44,132,[232,135,144,146,214],[['Method','Fit','Calibrate','Evaluate','Aggregation'],['Detector series','561','74','72','Pooled counts'],['Hybrid series','532','82','93','Pooled counts'],['Local U-Net','562','Reuse val.','145','Image mean'],['Structure study','447','115','145','Image mean']],46,17,(3,4))
txt(48,367,865,47,'Counts are physical images. The 145 validation images cover 131 observation dates.',16,gray)
takeaway('Local training and validation have no observation dates in common.')
slide(10,'SUBMISSION AUDIT     /     32 ORIGINAL FILES','[6]    Detector report PQ pools 122 views. Version 9 was scored separately after the deadline, submission 59817890.')
picture('history',39,128,518,250)
table(578,141,[79,94,79,90],[['Run','PQ','Public','Private'],['v9*',val('Y9'),'0.34','0.32'],['v10',val('Y10'),'0.33','0.30'],['v12',val('Y12'),'0.33','0.32']],42,15,(1,))
txt(578,326,330,64,'* Recovered YOLO26s output.\nThe other rows use YOLO11s.',15,gray)
takeaway('All five rejected files contained overlapping instances. The crosses carry no score.',16.6,rust)
slide(11,'RELATED APPROACHES     /     HYBRID SEGMENTATION','H2, H3, SAM and BOX    •    82 calibration images, 93 report images    •    The two refiners exported H3 unchanged [5].')
txt(44,109,861,41,'A failed run with nonfinite loss scored 0.003451 locally. Full precision restored training.',16,rust,True)
table(43,166,[180,146,140,102,111,192],[['System','Calibration','Report PQ','Public','Private','Decision'],['H2   repaired','0.4268','0.4323','0.36','0.35','Reference'],['H3   updated','0.4427','0.4443','0.36','0.34','Refiner input'],['SAM','0.4367','—','—','—','Retain H3'],['Box crop v5','0.4461','—','—','—','Retain H3']],44,16,(2,))
takeaway('A refiner had to improve calibration PQ by at least 0.01. Neither passed.')
roi(12,12,'PREPROCESSING     /     RADIAL AND SPATIAL CORRECTION',['Median filter','Brightness correction','Network input'],['3 × 3 neighborhood','Radial + cubic surface','CLAHE + normalization'],'The input retains the original 2,048 × 2,048 grid. Training sees the full disk.',ref='U and C    •    Yuan, chapter 2 [8]')
roi(13,13,'PREPROCESSING     /     CLASSICAL CANDIDATES',['Signed Laplacian','Thresholded','Filtered'],['Black −1 to white +1','Dark pixels','Size and location rules'],'At a cutoff of 0.0457 the full disk goes from 8,837 components to 23 retained regions.',ref='C    •    Signed response clipped for display [8]')
slide(14,'ARCHITECTURE     /     THREE-LEVEL U-NET','[2]    20121007131134Ch    /    U    /    Same 256 px crop. Diagram labels give spatial side length and feature channels.')
r=next(v for v in atlas if v['slide']==14)
photo(r['panels'][0]['key'],40,165,159);photo(r['panels'][1]['key'],762,165,159)
picture('architecture',207,136,547,214);label(40,330,159,'Input crop');label(762,330,159,'Probability')
txt(47,382,867,32,'Max pooling     •     Bilinear upsampling     •     122,321 parameters     •     One output channel',16,gray,False,'C')
takeaway('Skip connections carry fine spatial features from the encoder to the decoder.')
slide(15,'MODEL SELECTION     /     BASELINE U','All 13 logged epochs    •    Initial learning rate 0.001    •    Positive weight 20    •    Four-step gradient accumulation')
picture('training',44,110,872,300);takeaway('We selected epoch 9 using validation Dice. This is a development estimate.')
roi(16,16,'INFERENCE     /     INSTANCE EXTRACTION',['Probability','Binary mask','Connected regions'],['Black 0 to white 1','Threshold 0.50','Eight neighbors'],'One reference splits into two predictions. Their IoUs are 0.469 and 0.330.','Pink and cyan mark separate predicted objects.',True,'U    •    Original inference output')
roi(17,18,'PAIRED EXAMPLES     /     LARGEST FULL-IMAGE DICE GAIN',['Enhanced detail','Classical','U-Net'],['One reference','Disk Dice 0.1438','Disk Dice 0.6473'],'Local IoU rises from 0.679 to 0.715. False detections on the disk fall from 19 to 3.','error',ref='C vs U    •    Detail window 96–155')
roi(18,19,'PAIRED EXAMPLES     /     LARGEST FULL-IMAGE DICE LOSS',['Enhanced detail','Classical','U-Net'],['One reference','Disk Dice 0.2236','Disk Dice 0.0000'],'All three predictions are elsewhere on the disk. The small reference is missed.','error',True,'C vs U    •    Detail window 96–155')
if len(notes)==18:
 ppt.save(out/'research_presentation.pptx');sys.exit(0)

from score_tables import structure,hybrids,tuned,selectors
slide(19,'CONTROLLED REPLAY     /     TRAINING AND POST-PROCESSING','C, U, UC, TP, TC    •    Same 145 validation images. Public and private scores from late Kaggle submissions [6].')
table(44,121,[230,124,120,132,128,134],tuned(),42,17,(3,5))
txt(45,381,870,36,'Loss variant    •    Positive weight 5, Dice weight 0.7, learning rate 0.0001, epoch 3',16,gray)
takeaway('Calibrating U-Net removed 3,255 false detections and lost 32 matches in 249 records.')
slide(20,'ABLATION     /     FIXED CANDIDATES','W4 and W8    •    G and F share threshold 0.30, grouping radius 20 px and minimum area 20 px. Keep cutoffs 0.26 and 0.24.')
picture('fixed',35,112,559,318)
table(609,140,[109,99,99],selectors(),46,15.5,(4,))
txt(608,375,308,52,'G → F removes 1,652 and 1,797\nfalse detections, respectively.',15,gray)
takeaway('On validation, the classifier also lost 89 matches at width 4 and 57 at width 8.',16.7)
roi(21,22,'INSTANCE GROUPING     /     RECOVERED MATCH',['Reference','Width 4 baseline','Width 4 selected'],['One filament','Two identities','One identity'],'Best overlap increases from 0.417 to 0.746, clearing the matching threshold.','Each color denotes a separate instance within a panel.',ref='W4R and W4F    •    Same probability map')
roi(22,25,'INSTANCE GROUPING     /     OVERMERGING',['Reference','Width 4 baseline','Width 4 selected'],['Two filaments','Two identities','One identity'],'Full-disk Dice rises from 0.7571 to 0.7880 while PQ falls from 0.5414 to 0.4746.','Cyan and pink distinguish instances. The merged mask scores 0.415 and 0.318 against the two references.',True,'W4R and W4F')
roi(23,26,'FAILURE ANALYSIS     /     A MISSED FILAMENT',['Reference','Width 4 baseline','Width 4 selected'],['4,646 pixels','1,513 shared pixels','No shared pixels'],'Full-disk PQ rose from 0.2813 to 0.3123 despite the local omission.','error',True,'W4R and W4F    •    Crop radius ≈ 0.94 solar radii from center')
roi(24,24,'FAILURE ANALYSIS     /     FALSE DETECTIONS',['Original detail','Width 4 baseline','Width 4 selected'],['Lower right','3,175 extra pixels','Candidate absent'],'The largest reduction in false detections was 21 to 9 on one annotation record.','error',ref='W4R and W4F')
slide(25,'STRUCTURE STUDY     /     FIVE EPOCHS PER ARM','[4]    RTX 3070 Ti Laptop GPU, 8 GB    •    AdamW    •    Seed 42    •    Learning rate 0.001    •    447 fit, 115 calibration, 145 evaluation')
table(44,119,[95,230,129,135,135,145],[['Run','New supervision','Mask','Centerline','clDice','Links'],['E1','Foreground','Base','—','—','—'],['E2','Centerline','Base','0.3','—','—'],['E3','Topology','Base','0.3','0.2','—'],['E4','Neighbor links','Base','0.3','0.2','0.2']],42,16.5,(4,))
txt(47,343,870,82,'E4 checkpoint    •    Resume after epoch 3 with optimizer state. Repeat the interrupted epoch.\nControl    •    Keep the E4 network fixed and switch off learned links at decoding.',16,ink)
takeaway('One foreground threshold of 0.47 and a minimum area of 350 pixels apply to all arms.')
roi(26,33,'DECODER CONTROL     /     IDENTICAL WEIGHTS',['Reference','Components','Learned links'],['Two filaments','A single identity','Two identities'],'Left filament IoU increases from 0.088 to 0.674. The right reaches 0.654.','Cyan and pink distinguish objects within each panel.',ref='E4CC vs E4    •    Selected gain')
roi(27,34,'RECONNECTION     /     SELECTED SUCCESS',['Reference','Learned links','Join endpoints'],['Thin structure','IoU 0.000','IoU 0.644'],'Joining compatible endpoints up to 12 pixels apart helped 12 images and hurt 12.','error',ref='E4 vs E5    •    Before area filtering')
roi(28,35,'CANDIDATE SCORING     /     SELECTED LOSS',['Reference','Before selection','After selection'],['Small filament','IoU 0.772','IoU 0.000'],'At a cutoff of 0.15 we lost 106 matches and removed 1,932 false detections overall.','error',True,'E5 vs E6    •    14 features, gradient boosting')
slide(29,'STRUCTURE STUDY     /     RESULTS','Resumed E4 and completed E5–E6    •    CC uses the same E4 weights and conventional connectivity. Kaggle scores are late evaluations.')
picture('structure_replay',31,107,538,317);table(595,119,[111,105,106],structure(),37,15.5,(5,7))
takeaway('Selection improved PQ on 121 images, reduced it on 15 and left 9 unchanged.')
slide(30,'TEST TRANSFER     /     RECOVERED HYBRID EXPERIMENTS','H2 and H3 were submitted during the competition. The other three are late. Local scores pool 153 report records.')
table(44,125,[290,210,180,190],hybrids(),37,16,(2,))
txt(46,353,867,73,'ResNet-34 and EfficientNetV2-S    •    1,024 px tiles with 256 px overlap, four orientations\nNine tiles × four views × two networks = 72 tile evaluations per image for the ensemble.',16,gray)
takeaway('Both replays tie H2 at 0.35 private. One member needs 36 tile evaluations instead of 72.',16.2)
roi(31,30,'TEST EVIDENCE     /     180 UNLABELED OBSERVATIONS',['Detector Y12','Hybrid H3','Width 4 selected'],['58231453','58147464','59815212'],'The first two masks overlap. This test image cannot identify which system is correct.','Green shows submitted predictions. Numbers are Kaggle submission identifiers.',ref='YOLO11s v12, warm start v3, W4F')
slide(32,'UNCERTAINTY     /     PAIRED DATE BOOTSTRAP','131 validation dates    •    10,000 draws with replacement    •    Equal weight per sampled image    •    Fixed checkpoints and decisions')
picture('extra_intervals',40,108,879,315)
takeaway('Endpoint reconnection has a small estimated effect. Its 95% interval includes zero.',16.6)
slide(33,'ADDITIONAL CHECKPOINTS     /     FINE-TUNING AND WIDTH','TL and TM used learning rates 0.0001 and 0.0003. Signed denotes the modified output head. All private scores are late [6].')
picture('trial_comparison',42,110,876,309)
takeaway('The width stages differ in training duration, output head and selected threshold.',16.7)
slide(34,'CONCLUSIONS     /     NEXT EXPERIMENT','Thirty-one dates appear in both distributed training and test sets. A separate time period would test transfer to new dates.')
for j,(a,b) in enumerate([('Measure pixels and instances together','A missing boundary can invalidate two matches even as pixel Dice increases.'),('Keep the candidate list fixed when testing selection','Fewer false detections improve average PQ, with a cost in genuine matches.'),('Reserve unseen dates before the next search','Repeat across seeds and report outcomes by filament area and distance from the limb.')]):
 y=110+j*108;txt(43,y,72,71,'0'+str(j+1),32,teal,True);txt(127,y,792,36,a,20,navy,True);txt(127,y+37,793,37,b,16.7,ink)
 if j<2:block(128,y+90,782,1,'D2E1E3')
takeaway('A useful filament inventory needs accurate boundaries and an explicit count of omissions.')
refs()
assert len(ppt.slides)==len(notes)
ppt.save(out/'research_presentation.pptx')

