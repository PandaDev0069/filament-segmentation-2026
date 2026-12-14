"""Data for editable visual walkthrough. 'a' is a slide drawing namespace."""
def visual(a,n):
 slide,txt,block,picture,takeaway=a.slide,a.txt,a.block,a.picture,a.takeaway
 teal,navy,ink,gray,soft,blue,rust=a.teal,a.navy,a.ink,a.gray,a.soft,a.blue,a.rust
 rows=[r for r in a.atlas if r['slide']==n];r=rows[0] if rows else None
 def photo(key,x,y,size):picture('atlas/'+key,x,y,size,size)
 def frame(x,y,w,label,idx=None):
  from pptx.enum.shapes import MSO_SHAPE
  from pptx.util import Pt
  q=label['side']*w/2048;l=x+label['x']*w/2048;top=y+label['y']*w/2048
  for c,b in [('312824',2.8),('FFDD27',1.95)]:
   b0=a.sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(l),Pt(top),Pt(q),Pt(q));b0.fill.background()
   b0.line.color.rgb=a.rgb(c);b0.line.width=Pt(b);b0.shadow.inherit=False;b0.name='拡大範囲 '+str(label['index'])
  if idx:
   left=l-16 if idx!=2 else l+q+1
   block(left,top,15,16,'FFDD27');txt(left,top,15,16,str(idx),10,navy,True,'C')
  else:
   from pptx.enum.shapes import MSO_CONNECTOR
   line=a.sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(l+q),Pt(top+q*.5),Pt(x+w+8),Pt(y+w/2))
   line.line.width=Pt(1.5);line.line.color.rgb=a.rgb('FFDB2A')
   line.shadow.inherit=False
  if idx and idx>1:return
  z=a.sl.shapes.add_shape(MSO_SHAPE.CHEVRON,Pt(x+w+8),Pt(y+w/2-10),Pt(13),Pt(20));z.shadow.inherit=False;z.line.fill.background();a.fill(z,teal)
 def errlegend(text=''):
  for x,c,l in [(45,'00C581','共通'),(144,'FA5026','予測のみ'),(270,'1F7BFF','参照のみ')]:
   block(x,394,14,14,c);txt(x+21,383,91,35,l,14.3,ink,True)
  txt(380,383,537,35,text,14.5,gray,False,'R')
 def label(x,y,w,s):txt(x,y,w,36,s,15.5,navy,True,'C')
 def begin(k,src,meta=True):
  slide(n,k,('画像 '+r['image']+'　'+('注釈 '+r['view'].split('-')[0]+'　' if not r['view'].startswith('test-') else '') if meta else '')+src)
 def layout(titles):
  size=208 if len(titles)==3 else 264;top=143 if size==208 else 127
  x=43;label(x,top-37,size,'Hα 全面画像');photo(r['raw'],x,top,size);frame(x,top,size,r)
  for j,(p,title) in enumerate(zip(r['panels'],titles)):
   x0=(281+j*217) if size==208 else 358+j*289
   label(x0,top-37,size,title);photo(p['key'],x0,top,size)
  if size==208:
   txt(44,351,207,33,f"一辺 {r['side']} 画素を拡大",12.8,gray,False,'C')
   for j,title in enumerate(details[n]):txt(280+217*j,351,209,33,title,13.3,gray,False,'C')
 details={
 4:['同一座標の拡大','267 画素','452 画素'],
 5:['267 画素','571 画素','共通部分 264 画素'],
 13:['黒 −1　灰 0　白 ＋1','暗い画素を抽出','面積・寸法・位置で選別'],
 12:['3 × 3 画素の中央値','半径方向と三次曲面','CLAHE と正規化'],
 16:['黒 0　→　白 1','しきい値 0.50','8近傍で連結判定'],
 18:['参照は 1 個体','全面 Dice　0.1438','全面 Dice　0.6473'],
 19:['参照は 1 個体','全面 Dice　0.2236','全面 Dice　0.0000'],
 20:['暗い細線','面積 1,117 画素','最大 IoU　0.328'],
 22:['1 個体','2 個体','1 個体'],
 24:['円盤の右下','重なりなし　3,175 画素','同じ領域に予測なし'],
 25:['2 個体','2 個体','1 個体'],
 26:['面積 4,646 画素','一致 1,513 画素','一致 0 画素'],
 30:['YOLO11s-seg','複合モデル','幅4・選別あり']}
 if n==33:
  details[n]=['2 個体','1 個体','2 個体']
  begin('画素間の結合　／　分離に成功した例','E4CC・E4　　同じモデルで個体に分ける規則を比較。改善が大きい例。')
  layout(['参照マスク','通常の連結判定','学習した結合'])
  txt(43,383,875,35,'水色と桃色は別の個体。　　左の筋の IoU は 0.088 から 0.674、右の筋は 0.471 から 0.654。',14.1,gray,False,'C')
  takeaway('隣接画素を結ぶ条件を変えると、両方の筋が対応の基準を満たした。')
  return
 if n in (34,35):
  if n==34:
   details[n]=['細く折れ曲がる筋','IoU　0.000','IoU　0.644']
   begin('端点の再接続　／　改善が大きい例','E4・E5　　面積での除外に先立ち、端点間の距離が最大12画素の候補を検討。')
   layout(['参照マスク','再接続の前','再接続の後'])
   errlegend('水色は参照。右端の緑は検出できた部分。')
   takeaway('全面の PQ は12枚で上昇、12枚で低下し、121枚では変化しなかった。')
  else:
   details[n]=['小さな筋','IoU　0.772','IoU　0.000']
   begin('候補の選別　／　低下が大きい例','E5・E6　　調整用の70日で学習し、別の35日で採用しきい値を 0.15 に設定。')
   layout(['参照マスク','選別の前','選別の後'])
   errlegend('水色は参照。緑の領域が消え、青だけが残った。')
   takeaway('14特徴の勾配ブースティングによる選別で、対応していた筋が除かれた。',16.6,rust)
  return
 if n==3:
  begin('観測画像　／　暗部の形状','MAGFiLO [1, 6]　検証画像　　原画像の一辺は 2,048 画素。回転・反転なし。')
  layout(['原画像の拡大','参照マスクの重畳'])
  txt(44,392,868,34,'黄枠　一辺 370 画素の切り出し　　　　　　　　　　　　　　水色　専門家の注釈',14,gray)
  takeaway('長さ方向に沿って、筋の幅や曲がり方が変わる。')
 elif n==4:
  begin('観測画像　／　注釈の違い','比較対象 050101　　MAGFiLO [1, 6]　　水色は各注釈者が示した領域。')
  layout(['原画像の拡大','注釈者 A','注釈者 B'])
  txt(283,383,632,35,'水色は参照マスク。いずれも同じ画素範囲を表示した。',14.5,gray,False,'C')
  takeaway('注釈者による面積の差は 185 画素である。以下では注釈者 A の記録を使う。',16.6)
 elif n==5:
  begin('評価指標　／　小さな筋の画素を数える','W4F　　水色は参照、緑の単色は予測。右端は両者を重ねた結果。')
  layout(['参照マスク','幅4・選別あり','画素の対応'])
  errlegend('共通 264　　予測のみ 307　　参照のみ 3 画素')
  takeaway('IoU ＝ 264 / 574 ＝ 0.460　　　Dice ＝ 2 × 264 / (267 ＋ 571) ＝ 0.630',17)
 elif n==6:
  begin('評価指標　／　適合率と再現率','W4F　　同一画像・同一注釈の全3個体。IoU が 0.5 を超えた組を対応させた。')
  photo(r['raw'],43,143,208);label(43,106,208,'三つの参照領域')
  for j,f in enumerate(rows):
   frame(43,143,208,f,j+1);x=281+217*j;label(x,106,208,f"{j+1}　"+['対応あり','対応あり','対応なし'][j])
   photo(f['panels'][0]['key'],x,143,208);txt(x,351,208,33,'IoU　'+['0.746','0.666','0.460'][j],15,teal if j<2 else rust,True,'C')
  errlegend('個体単位　TP 2 件　 FP 1 件　 FN 1 件')
  takeaway('適合率 ＝ 対応数 / 予測数 ＝ 2 / 3　　　再現率 ＝ 対応数 / 参照数 ＝ 2 / 3',16.8)
 elif n==7:
  rr=[r for r in a.atlas if r['slide']==6]
  slide(n,'評価指標　／　Panoptic Quality','[3, 7]　W4F　20121007131134Ch　注釈 050103　　緑は共通、朱は予測のみ、青は参照のみ。計算には丸め前の値を使用。')
  for j,f in enumerate(rr):
   x=45+148*j;photo(f['panels'][0]['key'],x,159,139)
   txt(x,300,139,39,['0.746','0.666','対象外'][j],16,teal if j<2 else rust,True,'C')
  txt(45,108,430,45,'対応した二組の IoU を平均する',18,teal,True)
  txt(45,344,440,60,'SQ　形の一致度　　　 0.7061',19,navy,True)
  block(497,111,1,297,'CAD8E3')
  txt(528,107,390,47,'RQ　個体の認識精度',19,teal,True)
  txt(529,161,389,77,'対応数を、予測数と参照数の平均で割る。\n2 / ((3 ＋ 3) / 2) ＝ 0.6667',16,ink)
  block(524,260,389,121,soft)
  txt(543,270,348,49,'PQ ＝ SQ × RQ',22,navy,True);txt(543,316,345,52,'0.4708',28,teal,True)
  takeaway('一対一で対応数を最大にし、同数の場合は IoU の総和が大きい組を選ぶ。',16.5)
 elif n==11:
  begin('手法　／　基準 U の入力処理','[8]　粗密二段階のハフ変換。原画像にメディアン処理を施してから、円盤外を除いた。')
  for i,(p,t) in enumerate(zip([r['raw']]+[p['key'] for p in r['panels']],['観測画像','推定した円周','雑音低減・背景除去'])):
   x=43+297*i;label(x,100,280,t);photo(p,x,139,280)
  takeaway('円盤の中心と半径を求め、以降の輝度補正に使う。黄色の円は推定位置を示す。',16.1)
 elif n==12:
  begin('手法　／　基準 U の入力処理','[8]　基準 U の保存済み入力と再計算した画素値は完全に一致。補正後は 0〜255 に制限して表示。')
  layout(['雑音低減後','輝度補正後','モデル入力'])
  txt(273,383,648,35,'全段階を同じ座標、同じグレースケールで表示した。',14.5,gray,False,'C')
  takeaway('局所ヒストグラム平坦化で濃淡を強調し、全面の解像度を保って入力する。',16.4)
 elif n==13:
  begin('古典候補 C　／　Yuan（2011）第2章を参考に実装','[8] §§2.2–2.3　　輝度は 0〜1。応答は ±1 で表示を制限。白は抽出された前景。')
  layout(['符号付きラプラシアン','二値化直後','古典候補 C'])
  txt(43,383,875,35,'3 × 3 の中心は −8、周囲は ＋1。輝度を20区間に分け、平均応答が最大となる区間の上端を使う。',14.2,gray,False,'C')
  takeaway('この画像のしきい値は 0.0457。全面の連結成分は 8,837 個から 23 個に減った。',16.4)
 elif n==14:
  begin('手法　／　三段 U-Net','[2]　基準 U　　図中の px は一辺の画素数、ch は特徴マップ数。左右は同一領域の拡大。')
  photo(r['panels'][0]['key'],43,170,146);photo(r['panels'][1]['key'],771,170,146)
  label(43,130,146,'入力の一部');label(771,130,146,'前景確率')
  picture('architecture',192,151,576,182)
  txt(43,317,146,39,'正規化後',14,gray,False,'C');txt(771,317,146,39,'黒 0　→　白 1',14,gray,False,'C')
  txt(160,368,635,41,'入力 2,048 × 2,048 画素　　初段の特徴幅 8　　出力 1 チャネル',16,navy,True,'C')
  takeaway('点線は、縮小前の特徴を拡大経路に渡すスキップ接続である。')
 elif n==16:
  begin('推論　／　基準 U の出力','U　　確率画像と保存された予測マスクを使用。水色と桃色は異なる個体を表す。')
  layout(['前景確率','二値マスク','連結成分'])
  txt(258,383,655,35,'白は前景。右端の水色と桃色には、別々の番号が付いている。',14.5,gray,False,'R')
  takeaway('専門家が一本とした筋に対し、二つの予測の IoU は 0.469 と 0.330 である。',16.2,rust)
 elif n in [18,19]:
  begin('検証画像　／　全面 Dice の変化が'+('最大' if n==18 else '最小')+'の例','C・U　　単独注釈の例。拡大原画像のみ輝度 96〜155 を黒〜白に線形変換。')
  layout(['拡大・濃淡強調','古典候補 C','基準 U-Net'])
  errlegend('全面での誤検出　'+('19 件 → 3 件' if n==18 else '7 件 → 3 件'))
  takeaway('この筋の IoU は 0.679 から 0.715 に上昇し、全面での誤検出も減った。' if n==18 else '注釈は1個体。基準 U の予測は3個体あり、いずれも参照領域と重ならなかった。',16.3,teal if n==18 else rust)
 elif n==20:
  begin('誤りの分析　／　細長い構造の分断','U　　水色は参照マスク。右端は注釈と予測を重ねた結果。')
  layout(['原画像の拡大','参照マスク','基準 U-Net'])
  errlegend('参照面積の 71.4% を検出　　対応した個体は 0 件')
  takeaway('中央付近に取りこぼしがあり、どちらの断片も単独では IoU が 0.5 に届かない。',16.1,rust)
 elif n==22:
  begin('候補の選別　／　分断が解消した例','W4R・W4F　　水色は参照。予測欄では色で個体を区別。各条件で同じ確率画像を使用。')
  layout(['参照マスク','幅4・基準','幅4・選別あり'])
  txt(43,383,875,35,'予測欄では同じ色が同じ個体を示す。　　　統合半径 20 画素　　選別しきい値 0.26',14.5,gray,False,'C')
  takeaway('この筋との最大 IoU は 0.417 から 0.746 へ上昇し、対応条件を満たした。',16.7)
 elif n in [24,26]:
  begin('誤りの分析　／　'+('偽陽性' if n==24 else '太陽の縁での見落とし'),'W4R・W4F　　評価は記載した注釈者の参照領域に対するもの。')
  layout(['原画像の拡大' if n==24 else '参照マスク','幅4・基準','幅4・選別あり'])
  errlegend('全面の誤検出が最も減った注釈記録' if n==24 else '水色は参照。枠の中心は太陽半径の約 94% の位置。')
  takeaway('この注釈記録では、全面の偽陽性が 21 件から 9 件に減った。' if n==24 else 'この筋を見落とした一方、全面の PQ は 0.2813 から 0.3123 に上昇した。',16.7,teal if n==24 else rust)
 elif n==25:
  begin('誤りの分析　／　過剰な統合','W4R・W4F　　色は個体番号を区別する。水色と桃色は別個体。評価はこの注釈者の記録に限定。')
  layout(['参照マスク','幅4・基準','幅4・選別あり'])
  txt(43,383,875,35,'各欄で同じ色が同じ個体を表す。　　統合後の IoU は、上側が 0.415、下側が 0.318。',14.5,gray,False,'C')
  takeaway('全面 Dice は 0.7571 から 0.7880 へ上がり、PQ は 0.5414 から 0.4746 へ下がった。',16.2,rust)
 elif n==30:
  begin('提出内容の照合　／　テスト画像に正解の公開なし','Y12　solar-filament-0-33 v12　　H3　filament-v3-warm-start-pilot v3　　W4F　締切後の提出')
  layout(['検出器 Y12','複合モデル H3','追加提出 W4F'])
  txt(43,383,875,35,'緑はすべて提出マスク。　提出番号　58231453　　　　　　　 58147464　　　　　　 59815212',14,gray,False,'C')
  takeaway('Y12 と H3 の予測は重なり、W4F はこの筋を出力しなかった。正誤は判定できない。',15.8)


