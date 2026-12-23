from cluster_training import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from generate import render
a=np.load(repo/'work/cluster_input.npz');fit=np.load(repo/'work/cluster_fit.npz')
X=a['X'];base=a['ctrl'];run,src,f,w,p=a['rows'].T
main=~np.isin(run,['legacy','smoke']);n=main&(src=='normal');h=main&~n
late=f.astype(float)>.8;ids=fit['ids'];il=fit['il']
zh=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.titleweight':'bold','axes.titlepad':12,'text.color':'#142f48','axes.edgecolor':'#c2cfdd'})
def page(title,note):
 fig=plt.figure(figsize=(14,8),facecolor='#f5f8fc')
 fig.text(.065,.925,title,fontproperties=zh,fontsize=22)
 fig.text(.065,.869,note,fontproperties=zh,fontsize=12)
 fig.subplots_adjust(left=.1,right=.96,bottom=.1,top=.76,wspace=.32,hspace=.56)
 return fig
def savefig(fig,name):
 fig.savefig(out/(name+'.png'),dpi=145,bbox_inches='tight',pad_inches=.28);plt.close(fig)
def heat(ax,M,x,y,title,fmt='.1f',log=False):
 M=np.array(M);v=np.log1p(M) if log else M
 ax.imshow(v,cmap='YlGnBu',aspect='auto',vmin=0)
 ax.set_xticks(range(len(x)),x);ax.set_yticks(range(len(y)),y);ax.set_title(title,loc='left')
 for (i,j),t in np.ndenumerate(v):
    ax.text(j,i,format(M[i,j],fmt),ha='center',va='center',color='white' if t>.56*v.max() else '#112840')
def read(name):return list(csv.DictReader((out/(name+'.csv')).open()))
fig=page('01   錯例的來源與訓練階段','左上按各來源實際抽樣量換算。其他圖使用完整錯例紀錄。後期指每次訓練最後 20% 步數。')
a,b,c,d=fig.subplots(2,2).flat
rates=sorted(read('rates'),key=lambda r:-float(r['ppm']))
bars=a.barh([r['source'] for r in rates],[float(r['ppm']) for r in rates],color='#117976')
a.bar_label(bars,fmt='%.0f',padding=3);a.invert_yaxis();a.margins(x=.14);a.set_title('Errors per million sampled images',loc='left')
masks=[n,h,n&late,h&late]
heat(b,[[100*il[m].mean(),100*(X[m,0]>=.3).mean(),100*X[m,8].mean()] for m in masks],['i / l error','Overlap ≥30%','Has mm'],['Normal','Generated','Normal late','Generated late'],'Share of error images (%)')
pairs=['il','lt','ad','hn','ft','mn']
for ax,mask,title in [(c,n,'Normal'),(d,h,'Generated')]:
 vals=[]
 for j in range(5):
    sub=mask&(f.astype(float)>j/5)&(f.astype(float)<=(j+1)/5)
    ct=Counter(''.join(sorted((a,b))) for u,v in zip(w[sub],p[sub]) for a,b in zip(u,v) if a!=b)
    vals.append([ct[k] for k in pairs])
 heat(ax,vals,pairs,[f'{i*20}–{i*20+20}%' for i in range(5)],title+' · character swaps (log color)',',d',True)
savefig(fig,'01-sources')
fig=page('02   幾何分群與參數分布','K-means 僅使用八項幾何特徵。上排為各群平均值與組成，下排比較一般錯圖和 20 萬張隨機對照圖。')
a,b,c,d=fig.subplots(2,2).flat
cl=['C1','C2','C3']
heat(a,[[X[m,0].mean()*100,*X[m][:,[1,2,3,6]].mean(0)] for m in [main&(ids==i) for i in range(3)]],['Ov %','Mean pt','Δ pt','Δ deg','Min dx'],cl,'Cluster profiles · original units')
heat(b,[[100*(v==i).mean() for i in range(3)] for v in [fit['base'],ids[n],ids[h],ids[n&late]]],cl,['Control','Normal','Generated','Normal late'],'Cluster share by group (%)')
for ax,col,bins,title in [(c,0,np.arange(0,1.01,.025),'Max adjacent overlap'),(d,1,np.arange(20,83,2),'Mean font size (pt)')]:
 for mat,label,color in [(base,'Control','#526783'),(X[n],'Normal errors','#087d73'),(X[h],'Generated errors','#ce622e')]:
    ax.stairs(np.histogram(mat[:,col],bins)[0]*100/len(mat),bins,label=label,color=color,lw=2)
 ax.legend(frameon=False);ax.set_ylabel('% of group');ax.set_title(title,loc='left')
savefig(fig,'02-clusters')
fig=page('03   一般圖錯例的特徵與實例','左圖為錯例占比除以對照圖占比，色階取對數。右圖由 F2 訓練錯例重建，標籤為正解 → 當時預測。')
grid=fig.add_gridspec(1,2,width_ratios=[1.06,1],wspace=.19,left=.16)
ls=read('lift')
heat(fig.add_subplot(grid[0]),[[float(r[k]) for k in ('normal','F2','late')] for r in ls],['All runs','F2','Late'],[r['feature'] for r in ls],'Enrichment vs. random draws (×)', '.1f',True)
g=grid[1].subgridspec(3,3,wspace=.14,hspace=.78)
records=[r for r in map(json.loads,(ROOT/'models/hard/f2_nano_b64_500k/hard_examples.jsonl').open()) if r['type']=='error']
sub=X[run=='f2_nano_b64_500k']
assert len(sub)==len(records)
for i,(label,cond) in enumerate([('Large type · min dx ≥17',(sub[:,6]>=17)&(sub[:,1]>58.375)),('Small ink · no mm',(sub[:,4]<200)&(sub[:,8]==0)&(sub[:,0]<.3)),('Middle i/l · overlap >22.7%',(sub[:,6]<17)&(sub[:,9]>0)&(sub[:,0]>.2271))]):
 idx=[j for j in np.flatnonzero(cond) if records[j]['source']=='normal'][-3:]
 for k,j in enumerate(idx):
    r=records[j];ax=fig.add_subplot(g[i,k]);ax.axis('off')
    ax.imshow(render(r['truth'],[(v,t*4/3) for v,t in zip(r['clockwise_deg'],r['size_pt'])],r['x']),interpolation='nearest')
    if k==0:ax.text(0,1.12,label,transform=ax.transAxes,weight='bold')
    ax.text(.5,-.18,r['truth']+' → '+r['prediction'],transform=ax.transAxes,ha='center',family='monospace')
savefig(fig,'03-examples')
