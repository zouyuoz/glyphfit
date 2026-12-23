from pathlib import Path
import numpy as np,csv
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[2];out=root/'reports/raw-parameters'
data=np.load(root/'work/raw_audit.npz');r=data['raw'];ctrl=data['ctrl'];n=data['norm'];f=data['f2']
zh=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig=plt.figure(figsize=(15,9),facecolor='#f5f8fc')
fig.text(.075,.935,'原始參數能預測哪些圖片容易出錯？',fontproperties=zh,fontsize=23)
fig.text(.075,.88,'上排用 F2 Nano 一般錯例與隨機對照評估。下排比較各字母出現在不同位置的頻率，1 倍代表與隨機對照相同。',fontproperties=zh,fontsize=12)
gs=fig.add_gridspec(3,2,height_ratios=[1.6,1,1],top=.79,bottom=.06,left=.10,right=.97,hspace=.64,wspace=.34)
a=fig.add_subplot(gs[0,0])
scores=list(csv.DictReader((out/'performance.csv').open()))
rows=[scores[i] for i in [0,9,1,2,4,3]]
bars=a.barh([s['model'] for s in rows],[float(s['auc']) for s in rows],color=['#137968','#8a9eb4']+['#246696']*4)
a.set_xlim(.5,.97);a.invert_yaxis();a.bar_label(bars,fmt='%.3f',padding=4);a.set_title('ROC AUC · same boosted tree settings',loc='left')
def heat(ax,v,labels,y,title,fmt,limit):
 ax.imshow(v,aspect='auto',vmin=0,vmax=limit,cmap='YlGnBu')
 ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(y)),y);ax.set_title(title,loc='left')
 for (i,j),z in np.ndenumerate(v):ax.text(j,i,format(z,fmt),ha='center',va='center',color='white' if z>limit*.56 else '#162d45',size=9)
imp=np.array([float(s['drop']) for s in csv.DictReader((out/'importance.csv').open())]).reshape(4,4)
heat(fig.add_subplot(gs[0,1]),imp,list('1234'),['Letter','X','Angle','Size'],'AUC drop after permuting one field','.4f',.052)
def freq(x):
 return np.array([np.bincount(a,minlength=26)/len(x) for a in x[:,:4].T])
for i,(mask,title) in enumerate([(n,'Normal errors'),(~n,'Generated errors')]):
 v=freq(r[mask])/freq(ctrl)
 heat(fig.add_subplot(gs[i+1,:]),v,list('abcdefghijklmnopqrstuvwxyz'),['1','2','3','4'],title+' · letter frequency vs. random (×, color capped at 4)','.1f',4)
fig.savefig(out/'raw.png',dpi=145,bbox_inches='tight',pad_inches=.3)
for i in range(4):
 x=r[n&f];print(i,sorted([(round(t,2),chr(j+97)) for j,t in enumerate((freq(x)/freq(ctrl))[i])],reverse=True)[:4])
for i in range(3):
 def pair(x):return (x[:,8+i]>=6)&(x[:,9+i]<=-5)
 print(i,pair(r[n&f]).mean(),pair(ctrl).mean())
