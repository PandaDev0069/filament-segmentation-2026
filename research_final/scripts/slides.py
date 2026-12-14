"""Native editable Japanese slides with Japanese speaker notes. python 3.14."""
from voice import script
from pathlib import Path as P
import csv,json
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR,MSO_AUTO_SIZE
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image
base=P('research_final');fig=base/'figures';out=base/'presentations'
navy='102D42';ink='17364C';teal='00786E';blue='3568A4';rust='AE4427';gray='526B7D';mint='DEEFEC';soft='EFF4F7';white='FFFFFF';lt='B2DAD9'
ppt=Presentation();ppt.slide_width=Pt(960);ppt.slide_height=Pt(540);ppt.core_properties.title='太陽フィラメントの個体分割における候補選別の効果'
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
 r=p.add_run();r.text=txt;r.font.size=Pt(sz);r.font.name='Meiryo';r.font.bold=bold;r.font.color.rgb=rgb(c)
 rp=r._r.get_or_add_rPr();rp.set('lang','ja-JP');ea=OxmlElement('a:ea');ea.set('typeface','メイリオ');rp.append(ea)
def txt(x,y,w,h,t,sz=18,c=ink,b=False,align='L',name=None):
 z=sl.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h));z.name=name or t[:25];a=z.text_frame
 a.word_wrap=False;a.auto_size=MSO_AUTO_SIZE.NONE;a.margin_left=a.margin_right=a.margin_top=a.margin_bottom=0;a.vertical_anchor=MSO_ANCHOR.MIDDLE
 for i,line in enumerate(t.split('\n')):typeface(a.add_paragraph() if i else a.paragraphs[0],line,sz,c,b,align)
 return z
def picture(key,x,y,w,h):
 path=fig/(key+'.png')
 with Image.open(path) as im:ratio=im.width/im.height
 tw=min(w,h*ratio);th=tw/ratio
 sh=sl.shapes.add_picture(str(path),Pt(x+(w-tw)/2),Pt(y+(h-th)/2),Pt(tw),Pt(th));sh.name='図　'+key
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
 block(42,26,28,4,teal);txt(80,15,600,25,kicker,12,teal,True);txt(42,44,884,55,title,28,navy,True)
 block(42,498,876,1,'CFDCE1');txt(42,503,831,27,src,10.8,gray);txt(864,503,54,27,f'{n:02} / {len(notes)}',11,teal,True,'R')
def takeaway(t,sz=17,c=teal):
 block(42,438,4,40,c);txt(57,433,858,50,t,sz,c,True)
def metric(x,y,w,m,label,c=teal,sz=33):
 txt(x,y,w,56,m,sz,c,True);txt(x,y+57,w,30,label,15,gray)
def note(x,y,w,a,b,c=teal):
 txt(x,y,w,33,a,19,c,True);txt(x,y+38,w,64,b,16,ink)
import sys
from visual_sections import visual
atlas=json.loads((base/'research_data/roi_panels.json').read_text())
def show(n):visual(sys.modules[__name__],n)
slide(1,'','')
picture('disk',505,44,439,439)
txt(50,40,475,30,'太陽物理学　／　画像解析　　　　　　　　   2026.12',14,lt,True)
block(50,109,60,4,'5BD0BC')
txt(47,132,520,126,'太陽フィラメントの\n個体分割',40,white,True)
txt(50,274,500,72,'候補選別の効果を\n観測日別検証と提出記録から調べる',22,lt,True)
txt(50,419,485,40,'MAGFiLO 1.0　コンペティション版',16,white)
txt(50,492,890,30,'右図　20110914063134Lh　Hα 画像（疑似カラー）　[1, 6]　　　　　　　　　音声合成　VOICEVOX:玄野武宏',11,lt)
slide(2,'研究背景　／　データセット','[1, 6]　MAGFiLO 配布版の注釈・画像台帳　　図は注釈付き画像を集計')
for x,m,l in [(48,'707 枚','注釈付きの観測画像'),(272,'1,154 件','注釈者別の記録'),(503,'8,199 個','参照マスク'),(739,'180 枚','テスト画像')]:metric(x,104,200,m,l,sz=29)
picture('dataset',42,200,875,222);takeaway('注釈者ごとに採点し、画像内で平均する。各画像の重みは等しい。')
show(3)
show(4)
show(5)
show(6)
show(7)
slide(8,'実験設計　／　開発の経緯','実験台帳　Y9・Y10・Y12、H2・H3、U、E1〜E3　　日付は2026年の記録')
picture('timeline',42,98,872,108)
table(44,223,[230,138,165,148,190],[['実験系列','学習','調整','評価','集計'],['検出器の主要3条件','561枚','74枚','72枚','記録を合算'],['複合モデル','532枚','82枚','93枚','記録を合算'],['全面 U-Net','562枚','検証を兼用','145枚','画像均等'],['構造実験','447枚','115枚','145枚','画像均等']],39,16,(3,))
takeaway('全面 U-Net の学習525日と検証131日に、観測日の重複はない。')
slide(9,'実行履歴　／　締切前の32件と第9版の追試','Kaggle 提出履歴・復号監査　　Y9・Y10・Y12 は同じ72枚で評価。表の各欄は別の評価対象である。')
txt(568,103,353,36,'YOLO26s（v9）と YOLO11s（v10・v12）',14,teal,True)
picture('submissions',40,132,511,224)
table(572,145,[77,95,79,96],[['版','報告用','公開','非公開'],['v9 ※',val('Y9'),'0.34','0.32'],['v10',val('Y10'),'0.33','0.30'],['v12',val('Y12'),'0.33','0.32']],44,14.5)
txt(570,328,350,67,'※ v9 のみ保存出力を締切後に提出。\n提出番号 59817890。',14.5,gray)
txt(47,352,485,52,'青と緑の点は採点済みの27件を示す。',14,gray)
takeaway('却下された5件のすべてで、個体マスク間の重複を確認した。',18,rust)
slide(10,'複合モデル　／　再分割の採否','実験台帳　NAN、H2、H3、SAM、BOX　　[5]　調整用82枚と報告用93枚を区別した。')
txt(45,109,865,36,'初期学習では損失が非有限となり、報告用 PQ は 0.003451 であった。',16,rust,True)
table(44,158,[181,146,132,103,114,195],[['モデル','調整用 PQ','報告用 PQ','公開','非公開','採否'],['修正版 H2','0.4268',val('H2'),'0.36','0.35','比較基準'],['更新版 H3','0.4427',val('H3'),'0.36','0.34','再分割の基準'],['SAM 再分割',val('SAM'),'—','—','—','元の予測を維持'],['矩形切り出し v5',val('BOX'),'—','—','—','元の予測を維持']],43,15.5,(2,))
txt(46,382,860,34,'採用条件は、H3 に対して調整用 PQ が 0.01 以上改善することである。',16,gray)
takeaway('矩形切り出しの学習は完了したが、改善幅は約 0.0033 にとどまった。',17)
show(11)
show(12)
show(13)
show(14)
slide(15,'実験方法　／　基準モデルの選択','実験台帳　U　　幅8、122,321パラメータ。学習曲線は保存された全13エポックの記録。')
txt(45,107,867,47,'注釈者をエポックごとに交替　　初期学習率 0.001　　陽性重み 20　　勾配蓄積 4 回',16,ink,True)
picture('history',45,161,870,245)
takeaway('検証 Dice が最大となった第9エポックの重みを採用した。')
show(16)
slide(17,'実験結果　／　検証145枚の対応比較','実験台帳　C・U　　各点は1画像。三角印は画素精度と個体精度の変化が逆方向となった例。')
picture('discordance',39,112,536,310)
metric(608,134,280,'128 / 145 枚','Dice が上昇した画像',blue,29)
metric(608,241,280,'92 / 145 枚','PQ が上昇した画像',teal,29)
txt(609,351,295,57,'平均 PQ は 0.1247 から\n0.1579 に上昇した。',17,ink)
takeaway('右下の37枚では前景の重なりが増えた一方、個体の対応精度が下がった。',16.5,rust)
show(18)
show(19)
show(20)
slide(21,'比較分析　／　追加学習と二値化条件','実験台帳　U、T_precision_loss、UC、TC　　全条件を同じ検証145枚で評価した。')
picture('tuning',36,126,568,258)
note(630,136,278,'固定条件','しきい値 0.50\n面積制限なし',blue)
note(630,264,278,'調整後','しきい値 0.70 または 0.55\n最小面積 350 画素')
takeaway('調整後の改善を、重みの更新だけに帰属させることはできない。')
show(22)
slide(23,'比較分析　／　誤検出と見落とし','実験台帳　W4R〜W4F、W8R〜W8F　　平均 PQ は画像均等。偽陽性・真陽性は249注釈記録の合算。')
picture('widths',39,116,528,289)
txt(598,130,320,34,'基準から選別ありへの変化',17,teal,True)
table(596,184,[91,111,112],[['特徴幅','偽陽性','真陽性'],['4','−775 件','−15 件'],['8','−798 件','＋17 件']],45,15)
txt(596,338,326,65,'形状・輝度差など22特徴を利用。\n選別器は観測日で5分割した。',15,gray)
takeaway('候補生成の設定も変えたため、選別器を含む一連の処理として評価する。',16.6)
show(24)
show(25)
show(26)
slide(27,'不確かさ　／　観測日単位の対応付き再標本化','検証131日を復元抽出し、同じ日の全画像を保持。1万回の再標本化による百分位区間。')
picture('paired',42,132,877,255)
takeaway('幅間差の95%区間は −0.0085 から 0.0159 である。学習条件も異なる。',16.8)
slide(28,'構造実験　／　短期学習での比較','[4]　実験台帳　E1・E2・E3　　中心線損失の重み 0.3、個体別 clDice 損失の重み 0.2。')
picture('structure',35,118,565,292)
note(624,120,290,'共通条件','447枚で5エポック学習\n調整用115枚でしきい値を決定')
note(624,256,290,'評価条件','前景しきい値 0.47\n145枚を画像均等で集計',blue)
takeaway('中心線を加えると PQ は上昇し、接続性の損失も加えると低下した。')
slide(29,'追加検証　／　2026年12月14日（日本時間）','Kaggle CLI による締切後の採点　　各行は保存済みのモデルを使用。競技終了時の順位には含めない。')
rr={r['fileName'][:3]:r for r in data(base/'kaggle_artifacts/late/scores.csv')};pr={r['id']:r for p in (base/'kaggle_artifacts/late').glob('preflight*.json') for r in json.loads(p.read_text())}
rows=[['特徴幅・条件','予測マスク数','公開','非公開','提出番号']]
for k in ['W4R','W4F','W8R','W8F']:
 r=rr[k];rows.append(['幅'+k[1]+('　基準' if k[-1]=='R' else '　選別あり'),f"{pr[k]['instances']:,}",r['publicScore'] or '審査中',r['privateScore'] or '審査中',r['ref']])
table(53,132,[208,179,124,124,217],rows,46,18,(2,4))
txt(56,377,850,35,'全180枚を推論し、全マスクを復号して重複がないことを確認した。',16,gray)
takeaway('非公開スコアは、幅4で 0.25 から 0.28 へ、幅8で 0.24 から 0.27 へ上昇した。',16.4)
show(30)
from score_tables import structure,hybrids,tuned,selectors
slide(31,'追加検証　／　基準モデルと損失変更モデル','C・U・UC・TP・TC　　同じ検証145枚で判定条件を調整。公開・非公開は締切後の提出に対する公式評価。')
table(44,124,[237,104,145,132,123,129],tuned(True),42,16.5,(3,5))
txt(47,381,869,36,'面積の単位は画素。損失変更では正例の重み 5、Dice の重み 0.7、学習率 0.0001。',15,gray)
takeaway('基準 U の判定条件を変えると、誤検出は3,255件、正しい対応は32件減少した。',16.2)
slide(32,'構造実験　／　学習再開と比較の設計','E1〜E4　　RTX 3070 Ti Laptop GPU（8 GB）　　AdamW　　学習率 0.001　　乱数シード 42　　5エポック')
table(44,121,[87,234,123,135,137,152],[['条件','加えた教師信号','前景','中心線','clDice','画素間結合'],['E1','前景マスク','共通','—','—','—'],['E2','中心線','共通','0.3','—','—'],['E3','接続性','共通','0.3','0.2','—'],['E4','隣接画素の結合','共通','0.3','0.2','0.2']],41,16,(4,))
txt(47,341,870,82,'表中の数値は損失の重み。第3エポック末の状態から第4・第5エポックを実行した。\n同じ E4 の出力で、通常の連結判定（E4CC）と結合の強さを使う判定（E4）を比較した。',15.4,ink)
takeaway('前景しきい値 0.47、面積下限 350 画素。画素を結ぶ強さのしきい値は 0.50。',16.3)
show(33)
show(34)
show(35)
slide(36,'構造実験　／　検証結果と締切後の公式評価','E4CC と E4 は同じ重みを使用。右表は各条件のテスト画像180枚に対する Kaggle の採点結果。')
picture('structure_replay',33,108,535,318);table(590,116,[113,103,109],structure(True),37,15,(5,7))
takeaway('再接続後の候補を選別すると、249注釈の合計で誤検出は1,932件、真陽性は106件減った。',15.4)
slide(37,'比較実験　／　選別器の効果を分けて測る','W4G・W4F・W8G・W8F　　しきい値 0.30、統合半径 20 画素、面積下限 20 画素。採用しきい値は幅4で 0.26、幅8で 0.24。')
picture('fixed',35,110,555,318)
txt(609,100,307,32,'非公開スコア',16,teal,True)
table(607,143,[115,97,97],selectors(True),44,15,(4,))
txt(607,372,318,53,'全候補から選別後への誤検出の減少\n幅4で1,652件、幅8で1,797件',14.3,gray)
takeaway('検証 PQ はそれぞれ 0.0952、0.1046 上昇したが、真陽性は89件、57件減った。',16)
slide(38,'複合モデル　／　予測の再利用とテスト画像での再検証','H2・H3 は締切前、他の3件は締切後に提出。報告用 PQ は同じ93枚、153注釈の合算。')
table(44,123,[300,204,181,184],hybrids(True),37,16,(2,))
txt(45,352,877,76,'ResNet-34 と EfficientNetV2-S。一辺 1,024 画素の領域を、256 画素重ねて切り出す。\n2モデルの平均では、1枚につき 9 領域 × 4 方向 × 2 モデルで計 72 回の推論を行った。',15.7,gray)
takeaway('追加した単一モデルと確率平均は、ともに非公開スコア 0.35 で H2 に並んだ。',16.2)
slide(39,'不確かさ　／　追加実験の対応比較','検証131日を単位に1万回復元抽出。各画像の重みを等しくし、学習済みモデルと判定条件を固定した。')
picture('extra_intervals',40,108,879,315)
takeaway('端点の再接続による変化は小さく、95%区間にゼロが含まれた。')
slide(40,'追加検証　／　学習条件と特徴幅','TL と TM の学習率は 0.0001 と 0.0003。符号付は出力層の変更を表す。非公開スコアは締切後の提出結果。')
picture('trial_comparison',42,110,876,309)
takeaway('各段階で学習時間や二値化条件も変わったため、幅だけの効果は特定できない。',16.5)
slide(41,'考察　／　結論','検証画像を繰り返し使用した。区間には学習の初期値やモデル選択に伴う不確かさは含まれない。')
for j,(t,d) in enumerate([('画素と個体を別々に測る','隣接する二本を一つと数えると、前景の重なりが増えても対応を失う。'),('誤検出の減少と見落としを併記する','候補を固定した選別で、二つの幅とも検証 PQ が上がり、真陽性は減少した。'),('未知の観測日に対する評価を独立させる','筋の大きさや太陽の縁からの距離で層別し、初期値を変えた反復実験を行う。')]):
 y=116+j*105;txt(49,y,68,70,'0'+str(j+1),33,teal,True);txt(129,y,767,39,t,21,ink,True);txt(129,y+43,765,35,d,16.6,gray)
 if j<2:block(129,y+90,766,1,'DFE9E9')
takeaway('候補選別の評価には、失われたフィラメントの数と形の確認も必要である。',16.6)
slide(42,'参考文献　／　再現性','原著の書誌情報は論文末尾と references.bib に収録。音声合成　VOICEVOX:玄野武宏')
txt(47,117,425,31,'観測データと分割手法',19,teal,True);txt(506,117,390,31,'評価方法と再解析の記録',19,teal,True)
for i,(a,b) in enumerate([('[1]  Ahmadzadeh ほか（2024）','Hα 画像の手動注釈データ　Scientific Data'),('[2]  Ronneberger ほか（2015）','U-Net　MICCAI'),('[3]  Kirillov ほか（2019）','Panoptic Segmentation　CVPR'),('[4]  Shit ほか（2021）','clDice　CVPR'),('[5]  Ravi ほか（2024）','SAM 2　arXiv 2408.00714')]):
 txt(47,160+59*i,430,26,a,15,navy,True);txt(47,186+59*i,437,24,b,13.3,gray)
block(475,117,1,340,'CFDCE1')
for i,(a,b) in enumerate([('[6]  Kaggle（2026）','太陽フィラメント分割コンペティション'),('[7]  Ahmadzadeh　公開評価例','Self Evaluation Notebook　第6版'),('[8]  Yuan（2011）第2章','太陽円盤の推定とフィルター処理　NJIT 博士論文'),('実験台帳と再現用資料','実行記録と提出ファイルを紐付け、再採点した。')]):
 txt(506,159+76*i,412,29,a,15.7,navy,True);txt(506,188+76*i,412,26,b,13.4,gray)
assert len(ppt.slides)==len(notes)
ppt.save(out/'research_presentation_ja.pptx')
