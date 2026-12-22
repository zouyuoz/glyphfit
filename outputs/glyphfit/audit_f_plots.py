from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from collections import Counter
from generate import ROOT
out=ROOT.parents[1]/'reports/f-audit'
def read(name):
 with (out/name).open() as f:return list(csv.DictReader(f))
zh=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd6e2','text.color':'#142c43','axes.titleweight':'bold','axes.titlepad':10})
def sheet(title,note):
 f=plt.figure(figsize=(15,8.8),facecolor='#f4f8fc')
 f.text(.06,.93,title,fontproperties=zh,size=23)
 f.text(.06,.87,note,fontproperties=zh,size=13)
 f.subplots_adjust(top=.78,bottom=.09,left=.105,right=.95,wspace=.35,hspace=.52)
 return f
def heat(ax,z,xx,yy,title,fmt='.0f',log=True):
 z=np.asarray(z)
 value=np.log10(1+z) if log else z
 ax.imshow(value,cmap='YlGnBu',aspect='auto',vmin=0)
 ax.set_xticks(range(len(xx)),xx);ax.set_yticks(range(len(yy)),yy)
 ax.set_title(title,loc='left')
 for (i,j),v in np.ndenumerate(z):
  ax.text(j,i,format(v,fmt),ha='center',va='center',color='white' if value[i,j]>.52*value.max() else '#18314b')
def save(f,name):
 f.savefig(out/name,dpi=155,bbox_inches='tight',pad_inches=.3)
 plt.close(f)
table=read('training.csv')
late=[r for r in table if r['model']=='F180' and int(r['start'])==120000 and int(r['end'])==180000]
labels=['Normal','Overlap','IL-J','Angle','Size','Other']
f=sheet('F180K   /   生成器挑出的難題與一般圖的錯誤有何不同？','左上為每百萬張錯圖數（色階取對數）。其餘圖統計第 120,001 至 180,000 步，僅計實際答錯，不含低信心答對。')
a,b,c,d=f.subplots(2,2).flat
z=[float(r['ppm']) for r in table if r['model']=='F180'][:30]
heat(a,np.array(z).reshape(5,6),labels,['6–40k','40–80k','80–120k','120–150k','150–180k'],'Online errors per million',',.0f')
b.barh(labels,[float(r['ppm']) for r in late],color=['#14699f','#c15127','#c15127','#497c84','#497c84','#497c84'])
b.bar_label(b.containers[0],fmt='%.1f',padding=4);b.invert_yaxis();b.margins(x=.15);b.set_title('Late errors per million',loc='left')
for axis,key,title in [(c,'il','i / l confusion among errors (%)'),(d,'high','Overlap ≥ 30% among errors (%)')]:
 v=[100*int(r[key])/int(r['errors']) for r in late]
 axis.barh(labels,v,color='#087d73');axis.set_xlim(0,118);axis.invert_yaxis();axis.bar_label(axis.containers[0],fmt='%.1f',padding=4);axis.set_title(title,loc='left')
save(f,'01-training.png')
if not (out/'test.csv').exists() or not (out/'pair_rates.csv').exists():quit()
data=read('test.csv');pairs=read('pair_rates.csv')
f=sheet('固定權重測試   /   一般圖與高重疊圖分開看','左上使用同一批 100 萬張。右上從原 1,000 萬張中分層，數值為每百萬張錯圖數。下排僅測 F180K，字母對組別可能重疊。')
a,b,c,d=f.subplots(2,2).flat
models=['B','C','D','F20','F50','F180']
v=[int(data[0][k]) for k in models]
a.barh(models,v,color=['#67839e']*3+['#148577']*3);a.bar_label(a.containers[0],padding=4);a.invert_yaxis();a.margins(x=.16);a.set_title('Errors in the same 1M images',loc='left')
heat(b,[[1e6*int(r[k])/int(r['n']) for k in models] for r in data[2:6]],models,['≥30%','≥40%','i/l+j ≥40%','No mid i/l ≥30%'],'Errors per million by overlap',',.0f')
pairs.sort(key=lambda r:-float(r['ppm']))
for axis,key,title in [(c,'ppm','Low overlap (<30%) · errors per million'),(d,'errors','Low overlap (<30%) · actual errors')]:
 axis.barh([r['pair'] for r in pairs],[float(r[key]) for r in pairs],color='#14699f' if key=='ppm' else '#138171')
 axis.bar_label(axis.containers[0],fmt='%.0f',padding=3);axis.invert_yaxis();axis.margins(x=.14);axis.set_title(title,loc='left')
save(f,'02-test.png')
if not (out/'nano_test.csv').exists():quit()
series=['Q40','N300','N500']
names=['Q40 · 180k','Nano · 300k','Nano · 500k']
late=[r for r in read('nano_training.csv') if r['model']=='Q40' or r['end']!='180000']
normal=late[::6]
test=read('nano_test.csv')
f=sheet('困難樣本分布   /   Query-40 與 Query-Nano','左側為最後 6 萬步線上統計，各有 288 萬張一般圖。右側為固定 ONNX 分組測試。色階各圖獨立，字母對可重複計入。')
a,b=f.subplots(1,2)
a.remove()
a,c=f.add_gridspec(2,2)[:,0].subgridspec(2,1,hspace=.55).subplots()
heat(a,[[int(r[k]) for r in normal] for k in ['errors','high','il','outside']],names,['All errors','Overlap ≥30%','i / l','Outside rules'],'Normal images · error counts',log=False)
heat(c,[[1e6*int(r['errors'])/int(r['n']) for r in late[j::6]] for j in range(1,6)],names,['Overlap','i/l + j','Angle','Size','Other'],'Hard images · errors per million')
heat(b,[[1e6*int(r[k])/int(r['images']) for k in series] for r in test],names,['≥30%','≥40%','i/l+j ≥40%']+[r['subset']+' <30%' for r in test[3:]],'Held-out subsets · errors per million')
save(f,'03-nano.png')
