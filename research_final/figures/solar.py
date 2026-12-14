"""Data-only cover and native local example for lecture. No synthetic imagery."""
from build import *
stem='20110914063134Lh'
image=np.array(Image.open(G/f'train/train_images/{stem}.jpeg').convert('L'))
meta=json.loads((B/f'prepared/metadata/{stem}.json').read_text())['disk']
ys,xs=np.ogrid[:2048,:2048];rad=np.hypot(xs-meta['cx'],ys-meta['cy'])/meta['radius']
lim=np.percentile(image[rad<=.99],[.25,99.85])
val=np.clip((image.astype(float)-lim[0])/(lim[1]-lim[0]),0,1)
# Monotone display palette with no changes to geometry.
import matplotlib.colors as mc
cm=mc.LinearSegmentedColormap.from_list('solar',['#251626','#832B18','#DC5825','#FF9C48','#FFE1A5'])
pix=cm(val,bytes=True);pix[:,:,3]=np.clip((1.-rad)*200,0,1)*255
Image.fromarray(pix).save(R/'disk.png')
f,ax=plt.subplots(1,3,figsize=(11.0,3.7))
for j,(im,t) in enumerate([(image,'Hα 原画像'),(cv2.imread(str(B/f'prepared/images/{stem}.png'),0),'輝度補正・正規化'),(cv2.imread(str(B/f'prepared/candidates/{stem}.png'),0),'古典候補')]):
 ax[j].imshow(im,cmap='gray',vmin=0,vmax=255);ax[j].set_title(t);ax[j].axis('off')
f.subplots_adjust(wspace=.03);save('pipeline')
f,a=plt.subplots(figsize=(13.2,2.6));a.set_xlim(0,13);a.set_ylim(0,2.6);a.axis('off')
a.plot([.7,12.2],[1.26]*2,color='#ACC3C9',lw=2.2)
for j,(day,lbl) in enumerate([('9月30日','初回提出'),('10月16日','全面 U-Net'),('11月3日','検出器再評価'),('11月9日','候補の再分割'),('11月26日','正規化入力'),('12月9日','候補選別')]):
 x=.9+2.23*j;a.scatter(x,1.26,s=152,color=[U,U,U,T,T,T][j],zorder=3);a.text(x,1.93,day,ha='center',fontsize=15);a.text(x,.42,lbl,ha='center',fontsize=15)
save('timeline')

