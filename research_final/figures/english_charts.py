"""English charts from matched records and dated training logs."""
from pathlib import Path as P
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch
r=P('research_final/research_data')
o=P('research_presentation/revision_20261214/figures')
b=P('Final/processed_images/normalized_unet_full/tables')
blue='#3469A2';teal='#007B70';red='#BB4624';ink='#122F44';grey='#5D7484'
mpl.rcParams.update({'font.family':'Segoe UI','font.size':14,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlelocation':'left','pdf.fonttype':42})
def save(name):
 for a in plt.gcf().axes:
  a.set_axisbelow(True);a.grid(axis='y',color='#DCE7ED',lw=.85)
 for ext in ('png','pdf'):plt.savefig(o/(name+'.'+ext),dpi=220,bbox_inches='tight',pad_inches=.06)
 plt.close()
def graph():
 t=pd.read_csv(r/'mask_recalculation.csv').groupby(['image','code'])[['pq','pixel_dice']].mean().unstack('code')
 x=t.pixel_dice.U-t.pixel_dice.C;y=t.pq.U-t.pq.C;w=(x>0)&(y<0);assert w.sum()==37
 fig,ax=plt.subplots(figsize=(7.6,4.7))
 ax.scatter(x[~w],y[~w],s=38,c=blue,alpha=.76)
 ax.scatter(x[w],y[w],s=52,marker='^',c=red)
 ax.axvline(0,color=grey,lw=1);ax.axhline(0,color=grey,lw=1)
 ax.set(xlabel='Change in pixel Dice',ylabel='Change in instance PQ',title='U-Net minus classical filter, by image');save('discordance')
 d=pd.read_csv(b/'inventory.csv');f,axes=plt.subplots(1,2,figsize=(13.6,3.35),gridspec_kw={'width_ratios':[2,1]})
 for a,t,s,c in [(axes[0],d.image.str[:4].value_counts().sort_index(),'Observations per year',blue),(axes[1],d.annotators.value_counts().sort_index(),'Observers per image',teal)]:
  bars=a.bar(t.index.astype(str),t,width=.72,color=c);a.bar_label(bars,padding=3,fontsize=12)
  a.set_title(s);a.set_ylim(0,t.max()*1.24);a.tick_params(axis='x',labelsize=11)
 f.tight_layout();save('dataset')
 t=pd.read_csv(r/'submission_audit.csv').sort_values('date');fig,ax=plt.subplots(figsize=(8.1,4.1));xx=np.arange(1,33)
 for key,mark,color,lab in [('publicScore','o',blue,'Public'),('privateScore','s',teal,'Private')]:ax.scatter(xx,t[key],s=55,c=color,label=lab,marker=mark)
 bad=t.status!='COMPLETE';ax.scatter(xx[bad],np.full(bad.sum(),-.025),marker='x',color=red,label='Rejected',s=60)
 ax.set(xlabel='Submission order before the deadline',ylabel='Kaggle score',ylim=(-.055,.48),yticks=np.arange(0,.45,.1));ax.legend(loc='upper left',ncol=3,frameon=False);save('history')
 h=pd.read_csv(b/'training_history.csv');fig,ax=plt.subplots(1,2,figsize=(13,4.3))
 for v,c,l in [('train_loss',blue,'Training'),('val_loss',red,'Validation')]:ax[0].plot(h.epoch,h[v],color=c,lw=3,marker='o',label=l)
 ax[0].legend(frameon=False);ax[0].set_title('Loss');ax[1].plot(h.epoch,h.val_dice,lw=3,color=teal,marker='o');ax[1].set_title('Validation Dice')
 for a in ax:
  a.axvline(9,ls='--',color=grey);a.set(xlabel='Epoch',xticks=range(1,14,2))
 ax[1].set_ylim(.28,.64);ax[1].text(9,.603,'Epoch 9    0.5669',ha='center',color=teal,backgroundcolor='white')
 fig.tight_layout();save('training')
 fig,ax=plt.subplots(figsize=(10.3,4));ax.axis('off');ax.set(xlim=(0,12),ylim=(0,4))
 for i in range(7):
  k=min(i,6-i);x=1+i*1.66;y=3.4-.94*k
  ax.add_patch(FancyBboxPatch((x-.76,y-.32),1.52,.64,boxstyle='round,pad=0.03,rounding_size=.08',facecolor=ink if i==3 else blue if i<3 else teal,edgecolor='none'))
  ax.text(x,y,f'{2048//2**k:,} px\n{8*2**k} ch',ha='center',va='center',color='white')
  if i<3:
   ax.annotate('',(1+1.66*(6-i)-.79,y),(x+.79,y),arrowprops=dict(arrowstyle='->',color=grey,linestyle='--',lw=1.9))
   ax.text(6,y+.12,'skip',ha='center',fontsize=13,color=grey)
  if i:
   s=1 if i<=3 else -1
   ax.annotate('',(x-.64,y+.33*s),(x-1.01,y+.65*s),arrowprops=dict(arrowstyle='-|>',color=ink,lw=2))
 save('architecture')
if __name__=='__main__':graph()

