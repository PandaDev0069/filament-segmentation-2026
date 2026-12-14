"""Rebuild paired intervals, selection and fixed-candidate comparisons from measured scores."""
from pathlib import Path as P
import numpy as np,pandas as pd,json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator
N='#112F46';T='#00796F';U='#3568A4';O='#AB4123';G='#718493'
f=P('research_final');a=f/'local_evaluation'
pairs=pd.read_csv(a/'paired.csv').set_index('after');pairs.index=pairs.before+'_'+pairs.index
v={r.id:r.pq for r in pd.read_csv(f/'research_data/experiment_registry.csv').itertuples()}
v.update({p.stem:json.loads(p.read_text()).get('pq') for p in (a/'submissions').glob('*.json')})
def save(fig,name):
 fig.savefig(dest/(name+'.png'),dpi=210,facecolor='white');plt.close(fig)
def line(x,y,t,c=N):x.text(.02,y,t,transform=x.transAxes,va='center',ha='left',color=c,fontweight='bold')
for ja in (False,True):
 dest=f/'figures' if ja else P('research_presentation/revision_20261214/figures')
 mpl.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/meiryo.ttc').get_name() if ja else 'Segoe UI','font.size':14,'axes.edgecolor':'#CCD8DC','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':N,'text.color':N,'xtick.color':N,'ytick.color':N,'axes.titleweight':'bold','axes.titlepad':12,'axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0})
 fig,ax=plt.subplots(figsize=(9.4,5.3));fig.subplots_adjust(left=.13,bottom=.24,top=.87,right=.98);x=np.arange(4)
 for i,(w,c) in enumerate([('4',U),('8',T)]):
  vv=[v['W'+w+s] for s in 'RPGF'];bars=ax.bar(x+(.19 if i else -.19),vv,.35,color=c,label=('幅 ' if ja else 'Width ')+w,zorder=3)
  ax.bar_label(bars,labels=[f'{z:.3f}' for z in vv],padding=4,fontsize=13,color=c)
 ax.set_ylim(0,.409);ax.yaxis.set_major_locator(MultipleLocator(.1));ax.set_ylabel('検証 PQ' if ja else 'Validation PQ')
 ax.set_xticks(x,['R  基準','P  条件調整','G  全候補','F  選別後'] if ja else ['R   Reference','P   Tuned','G   All','F   Kept'])
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,ncol=2)
 ax.grid(axis='y',color='#DAE4EB',zorder=0);ax.axvspan(1.54,3.47,facecolor='#E7F4F1')
 ax.set_title('同一の確率画像から個体を作る' if ja else 'Four decisions on the same probability map',fontsize=16)
 save(fig,'fixed')
 fig,ax=plt.subplots(figsize=(13.3,4.7));fig.subplots_adjust(left=.31,bottom=.21,top=.95,right=.765)
 items=['E4CC_E4','E4_E5','E5_E6','W4G_W4F','W8G_W8F']
 desc=['画素間の結合判定','端点の再接続','構造モデルの選別','幅4の選別','幅8の選別'] if ja else ['Learned links','Join endpoints','Select after joining','Select at width 4','Select at width 8']
 ax.axvline(0,color=G,lw=1.3);ax.set_ylim(4.55,-.55);ax.set_yticks(range(5),[b+'    '+k.replace('_',' → ') for k,b in zip(items,desc)])
 for j,k in enumerate(items):
  r=pairs.loc[k];c=T if r.low>0 else O
  ax.plot([r.low,r.high],[j,j],color=c,lw=3.4,solid_capstyle='round');ax.scatter(r.delta,j,s=95,color=c,zorder=6)
  ax.text(.127,j,f'{r.delta:+.4f}   [{r.low:.5f}, {r.high:.5f}]',color=c,va='center',fontsize=13)
 ax.set_xlim(-.012,.124);ax.set_xlabel('検証 PQ の対応差と 95% 区間' if ja else 'Change in validation PQ with 95% intervals')
 ax.grid(axis='x',color='#DAE4EB');ax.spines['left'].set_visible(False)
 save(fig,'extra_intervals')
 fig,ax=plt.subplots(figsize=(8.1,5.0));fig.subplots_adjust(left=.31,bottom=.16,top=.94,right=.97)
 labs=(['マスク','中心線','接続性','通常の連結','学習した結合','再接続','選別'] if ja else ['Mask','Centerline','Topology','Components','Learned links','Join ends','Selection'])
 codes='E1 E2 E3 E4CC E4 E5 E6'.split();bars=ax.barh(range(7),[v[c] for c in codes],color=[G,U,O,G,T,T,T],height=.62,zorder=2)
 ax.invert_yaxis();ax.set_yticks(range(7),[c+'   '+l for c,l in zip(codes,labs)],fontsize=13.5);ax.set_xlim(0,.325)
 ax.bar_label(bars,fmt='%.4f',padding=6,fontsize=13.5)
 ax.grid(axis='x',color='#DAE4EB');ax.xaxis.set_major_locator(MultipleLocator(.1));ax.set_xlabel('検証 PQ' if ja else 'Validation PQ')
 save(fig,'structure_replay')

 if ja:
  from PIL import Image
  imroot=f/'figures/atlas'
  fig,axs=plt.subplots(3,4,figsize=(11,8.2))
  fig.subplots_adjust(left=.01,right=.99,hspace=.26,wspace=.04,bottom=.01,top=.915)
  for rr,(idx,caps) in enumerate([(33,['Hα  20130828141354Bh','参照  040301','通常の連結判定','学習した結合']),(34,['Hα  20141004075414Th','参照  010203','再接続の前','再接続の後']),(35,['Hα  20121218063534Lh','参照  010402','選別の前','選別の後'])]):
   rec=next(v for v in json.loads((f/'research_data/roi_panels.json').read_text()) if v['slide']==idx)
   for j,t in enumerate([rec['raw']]+[qq['key'] for qq in rec['panels']]):
    ax=axs[rr,j];im=Image.open(imroot/(t+'.png'));ax.imshow(im,cmap='gray',vmin=0,vmax=255)
    if not j:
     ax.add_patch(mpl.patches.Rectangle((rec['x']-.5,rec['y']-.5),rec['side'],rec['side'],fill=False,lw=1.8,ec='#ffdf26'))
     ax.plot([rec['x']+rec['side'],2047],[rec['y']+rec['side']/2,1024],lw=1.5,c='#ffdf26')
    ax.set_axis_off();ax.set_title(caps[j],fontsize=12.5,pad=4)
  save(fig,'new_examples')

 official={z.fileName[:-4]:float(z.privateScore) for path in [a/'scores.csv',f/'kaggle_artifacts/late/scores.csv'] for z in pd.read_csv(path).itertuples()}
 fig,axs=plt.subplots(1,2,figsize=(13.4,4.7))
 fig.subplots_adjust(left=.126,right=.97,top=.81,bottom=.21,wspace=.55)
 for j,(ax,ks) in enumerate(zip(axs,[['TM','TR','TL','TP'],['A1','A2','A3','W4R']])):
  names=([['学習率・中','正則化','学習率・低','損失変更'],['幅1','幅1・符号付','幅2・符号付','幅4・符号付']] if ja else [['Medium LR','Regularized','Low LR','Loss variant'],['Width 1','Signed 1','Signed 2','Signed 4']])[j]
  ax.set_title((['追加学習の4条件','段階的な幅の拡張'] if ja else ['Four fine-tuning trials','Successive width stages'])[j],fontsize=17,pad=12)
  for i,(vals,color,legend) in enumerate([([v[k] for k in ks],U,'検証 PQ' if ja else 'Validation PQ'),([official[k] for k in ks],T,'非公開スコア' if ja else 'Private score')]):
   bars=ax.barh(np.arange(4)+(.185 if i else -.185),vals,height=.35,color=color,label=legend,zorder=3)
   ax.bar_label(bars,fmt='%.2f' if i else '%.4f',fontsize=12.4,padding=4,color=color)
  ax.set_yticks(np.arange(4),[k+'   '+name for k,name in zip(ks,names)],fontsize=12.7)
  ax.invert_yaxis();ax.set_xlim(0,.355);ax.xaxis.set_major_locator(MultipleLocator(.1));ax.grid(axis='x',color='#DAE4EB')
 fig.legend(*axs[1].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2,fontsize=14)
 save(fig,'trial_comparison')

