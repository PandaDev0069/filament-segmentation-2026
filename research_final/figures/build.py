"""Rebuild all panels from native records with the project Python interpreter."""
from pathlib import Path as P
import sys
sys.path.insert(0,str(P('research_final/scripts').resolve()))
from rescore import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, patches
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
N='#112F46';T='#00796F';U='#3568A4';O='#BD4D29';G1='#657A89';bg='#EDF4F6'
font=FontProperties(fname='C:/Windows/Fonts/meiryo.ttc').get_name()
mpl.rcParams.update({'font.family':font,'font.size':14,'axes.edgecolor':'#CCD8DC','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':N,'text.color':N,'xtick.color':N,'ytick.color':N,'axes.titleweight':'bold','axes.titlepad':12,'pdf.fonttype':42,'axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0})
R=P('research_final/figures')
reg=pd.read_csv(D/'experiment_registry.csv').set_index('id')
def save(name):
 f=plt.gcf()
 for suffix in ['.png','.pdf']:f.savefig(R/(name+suffix),dpi=245,bbox_inches='tight',pad_inches=.11,facecolor='white')
 plt.close(f)
def grid(ax,axis='y'):
 ax.grid(axis=axis,color='#DFE9EC',lw=.8);ax.set_axisbelow(True)
def title(ax,t):ax.set_title(t,loc='left',fontsize=16)
def bars(ax,names,Y,color=T,rotation=0):
 bars=ax.bar(range(len(names)),Y,color=color,width=.64)
 ax.set_xticks(range(len(names)),names,rotation=rotation);grid(ax);ax.set_ylim(0,max(Y)*1.2);ax.bar_label(bars,padding=4,fontsize=12)
def dataset():
 a=pd.read_csv(B/'tables/inventory.csv')
 fig,axs=plt.subplots(1,2,figsize=(14,3.6),gridspec_kw={'width_ratios':[2.4,1]})
 yrs=a.image.str[:4].value_counts().sort_index()
 bars(axs[0],yrs.index,yrs.values,U);axs[0].tick_params(axis='x',labelsize=11)
 title(axs[0],'観測年別の画像数（枚）');ys=a.annotators.value_counts().sort_index()
 bars(axs[1],[f'{n}名' for n in ys.index],ys.values)
 title(axs[1],'注釈者数別の画像数（枚）');save('dataset')
def history():
 f,ax=plt.subplots(1,2,figsize=(13,3.3),layout='constrained')
 h=pd.read_csv(B/'tables/training_history.csv')
 for a,y,l,c in [(ax[0],h.train_loss,'学習',U),(ax[0],h.val_loss,'検証',O),(ax[1],h.val_dice,'検証 Dice',T)]:
  a.plot(h.epoch,y,color=c,marker='o',label=l,lw=2.5,ms=6)
 for i,a in enumerate(ax):
  a.set_xticks([1,3,5,7,9,11,13]);a.set_xlabel('エポック');a.axvline(9,color=N,ls='--',lw=1.2);grid(a);title(a,['損失','検証 Dice'][i])
 ax[0].legend(frameon=False,ncol=2,loc='upper right',fontsize=12)
 ax[1].set_ylim(.27,.64);ax[1].annotate('第9エポック　0.5669',(9,.567),(5.7,.599),fontsize=13,color=T);save('history')
def architecture():
 f,a=plt.subplots(figsize=(13,3.65));a.set(xlim=(-.1,13.7),ylim=(-.08,4));a.axis('off')
 pts=[(1,3.35),(2.9,2.4),(4.8,1.45),(6.7,.5),(8.6,1.45),(10.5,2.4),(12.4,3.35)]
 for i,(x,y) in enumerate(pts):
  c=[U,U,U,N,T,T,T][i];j=min(i,6-i)
  a.add_patch(patches.FancyBboxPatch((x-.86,y-.42),1.72,.84,boxstyle='round,pad=.03,rounding_size=.08',facecolor=c,edgecolor='none'))
  a.text(x,y,f'{2048//(2**j):,} px\n{8*2**j} ch',ha='center',va='center',color='white',fontsize=13,linespacing=1.2)
  if i:
   xx,yy=pts[i-1];a.annotate('',(x-.58,y+(.45 if i<4 else -.45)),(xx+.82,yy+(-.15 if i<4 else .15)),arrowprops=dict(arrowstyle='-|>',lw=1.8,color=N))
  if i<3:
   a.annotate('',(pts[-i-1][0]-.93,y),(x+.93,y),arrowprops=dict(arrowstyle='-|>',color=G1,ls='--',lw=1.6))
   a.text(6.7,y+.11,'特徴を連結',ha='center',va='bottom',fontsize=11,color=G1)
 a.text(.2,.23,'縮小　最大値プーリング',color=U,fontsize=14);a.text(9.25,.23,'拡大　双線形補間',color=T,fontsize=14)
 save('architecture')
def paired():
 data=pd.read_csv(D/'paired_by_date.csv');d=data[data.metric.eq('pq')].set_index(['base','comparison'])
 f,a=plt.subplots(figsize=(11.8,3.25))
 labels=['基準 U − 古典候補','幅4　選別あり − 基準','幅8　選別あり − 基準','選別後　幅4 − 幅8']
 for i,key in enumerate([('C','U'),('W4R','W4F'),('W8R','W8F'),('W8F','W4F')]):
  r=d.loc[key];x=r.delta;c=[U,T,T,O][i]
  a.errorbar(x,3-i,xerr=[[x-r.lower],[r.upper-x]],color=c,capsize=6,lw=3,fmt='o',markersize=9)
  a.text(.085,3-i,f'{x:+.4f}',ha='left',va='center',color=c,fontweight='bold')
 a.axvline(0,color=N,ls='--',lw=1.2);a.set(xlim=(-.02,.10),ylim=(-.5,3.5),yticks=range(4),yticklabels=labels[::-1],xlabel='平均 PQ の差（点）と観測日別の95%区間')
 a.set_xticks(np.arange(-.02,.081,.02));grid(a,'x');save('paired')
def cases():
 names=['20220104043050Uh','20200105073250Uh'];gt={}
 for id,rle in gtstream():
  stem=id.split('-')[-1]
  if stem in names:gt[stem]=coco.decode(rle).astype(bool)
 fig,axs=plt.subplots(2,4,figsize=(12.8,5.3));fig.subplots_adjust(wspace=.04,hspace=.08)
 crop=[]
 for i,stem in enumerate(names):
  a=gt[stem];y,x=np.where(a);cy,cx=int((y.min()+y.max())/2),int((x.min()+x.max())/2)
  h=max(155,int(max(np.ptp(y),np.ptp(x))*.76));cy,cx=np.clip([cy,cx],h,2048-h)
  box=np.s_[cy-h:cy+h,cx-h:cx+h]
  im=cv2.imread(str(B/f'prepared/images/{stem}.png'),0)[box].astype(float)/255
  s=pd.read_csv(B/'analysis/validation_paired_comparison.csv').set_index('image').loc[stem+'.jpeg']
  masks=[None,a[box],cv2.imread(str(B/f'prepared/candidates/{stem}.png'),0)[box]>0,cv2.imread(str(B/f'predictions/{stem}_unet.png'),0)[box]>0]
  crop.append([stem,cy-h,cx-h,2*h,s.candidate_dice,s.unet_dice])
  for j,m in enumerate(masks):
   ax=axs[i,j];ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
   if not i:ax.set_title(['正規化画像','参照マスク','古典候補','基準 U-Net'][j],fontsize=14)
   if not j:ax.set_ylabel(['改善例','見落とし例'][i],fontsize=14,labelpad=8)
   rgb=np.repeat(im[:,:,None],3,axis=2)
   if j:
    rgb*=.68;rgb[m]=np.array([[0,.847,1.],[0,.937,.608],[0,.937,.608]][j-1])
   ax.imshow(rgb,interpolation='nearest')
   ax.text(.04,.05,[stem[:8],f'{2*h} × {2*h} px',f'Dice {s.candidate_dice:.4f}',f'Dice {s.unet_dice:.4f}'][j],transform=ax.transAxes,fontsize=11,color='white',bbox=dict(fc=N,ec='none',alpha=.9,pad=2.5))
 pd.DataFrame(crop,columns='image y0 x0 width_px C_Dice U_Dice'.split()).to_csv(D/'case_windows.csv',index=False);save('cases')
def methods():
 f,a=plt.subplots(figsize=(11.2,4.6));ids=['W4R','W4P','W4F','W8R','W8P','W8F'];x=np.array([0,1,2,3.6,4.6,5.6]);vals=reg.loc[ids,'pq']
 b=a.bar(x,vals,width=.76,color=[G1,U,T]*2);grid(a);a.set_ylim(0,.405);a.set_ylabel('平均 PQ');a.set_xticks(x,['基準','統合','選別あり']*2);a.bar_label(b,fmt='%.4f',padding=4,fontsize=14);a.text(1,.382,'特徴幅 4',ha='center');a.text(4.6,.382,'特徴幅 8',ha='center');save('widths')
 f,ax=plt.subplots(figsize=(9.6,4.1));z=np.arange(3)
 for offset,m,title_,c in [(-.18,'pq','平均 PQ',U),(.18,'dice','平均 Dice',T)]:
  b=ax.bar(z+offset,reg.loc[['E1','E2','E3'],m],width=.35,label=title_,color=c);ax.bar_label(b,fmt='%.4f',padding=4,fontsize=12)
 ax.set_ylim(0,.62);ax.set_xticks(z,['マスクのみ','＋ 中心線','＋ 中心線・接続性']);ax.legend(ncol=2,loc='upper left',frameon=False,fontsize=12);grid(ax);save('structure')
 f,a=plt.subplots(figsize=(10.2,3.6));x=reg.loc[['U','T_precision_loss','UC','TC'],'pq'];b=a.barh(range(4),x[::-1],color=[T,U,T,U]);a.set_yticks(range(4),['追加学習・調整後','元の重み・調整後','追加学習・固定条件','元の重み・固定条件']);a.set_xlim(0,.33);a.bar_label(b,fmt='%.4f',padding=6,fontsize=13);a.set_xlabel('平均 PQ');grid(a,'x');save('tuning')
def gallery():
 m=pd.read_csv(D/'mask_recalculation.csv');s=m.groupby(['image','code'])[['pq','pixel_dice']].mean().unstack()
 x=s.pixel_dice.U-s.pixel_dice.C;y=s.pq.U-s.pq.C;k=(x>0)&(y<0);assert k.sum()==37
 f,a=plt.subplots(figsize=(8.2,5.1));a.scatter(x[~k],y[~k],s=35,color=U,alpha=.85);a.scatter(x[k],y[k],s=40,c=O,marker='^',label='Dice 上昇・PQ 低下（37枚）')
 a.set(xlabel='Dice の差（基準 U − 古典候補）',ylabel='PQ の差（基準 U − 古典候補）');a.axhline(0,c=G1,lw=1);a.axvline(0,c=G1,lw=1);a.legend(frameon=False,fontsize=12,loc='lower right');grid(a);save('discordance')
 sub=pd.read_csv(D/'submission_audit.csv').sort_values('date');f,a=plt.subplots(figsize=(12,3.65))
 for m,c,mark,l in [('publicScore',U,'o','公開'),('privateScore',T,'s','非公開')]:
  a.scatter(np.arange(1,33),sub[m],s=55,c=c,marker=mark,label=l)
 a.scatter(np.arange(1,33)[sub.status.eq('ERROR')],[-.025]*5,color=O,marker='x',s=55,label='却下（点数なし）')
 a.set(xticks=[1,5,10,15,20,25,30,32],yticks=[.1,.2,.3,.4],xlabel='締切前の提出順（第1〜32件）',ylabel='Kaggle スコア',ylim=(-.045,.47));grid(a);a.legend(ncol=3,frameon=False,loc='upper left',fontsize=12);save('submissions')
 f,ax=plt.subplots(1,2,figsize=(13,3.4),layout='constrained')
 session=json.loads((P('research_final/kaggle_artifacts/outputs/filament-box-crop-v5/v1/session_timing.json')).read_text())
 for i,(ids,y,l) in enumerate([(['H2','H3','BOX'],[json.loads((P('Best/analysis_2026_11_08/latest_run_evidence.json')).read_text())['papermill_seconds']/3600,session['prior_full_run_seconds']/3600,session['seconds']/3600],'実行時間（時間）'),(['幅4','幅8'],[30777,122321],'パラメータ数')]):
  b=ax[i].bar(ids,y,width=.6,color=[U,T,G1][:len(y)]);ax[i].bar_label(b,fmt='%.2f' if i==0 else '%.0f',padding=3);ax[i].set_ylim(0,max(y)*1.24);grid(ax[i]);title(ax[i],l)
 save('resources')
if __name__=='__main__':
 dataset();architecture();history();paired();cases();methods();gallery()
