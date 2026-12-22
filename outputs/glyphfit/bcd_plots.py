"""Visualization, contact sheets and offline review gallery for bcd_report.py."""
from bcd_report import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import base64,io
from PIL import Image, ImageDraw, ImageFont

colors=['#14649f','#008373','#c05128']
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
zh=FontProperties(fname=font)
ink='#18334a'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#c2d1df','text.color':ink,'axes.titlecolor':ink,'axes.labelcolor':ink,
    'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlepad':12})
def table(name):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def page(title,note,w=15,h=8):
    f=plt.figure(figsize=(w,h),facecolor='#f5f8fb')
    f.text(.055,.929,title,fontproperties=zh,size=22)
    f.text(.055,.865,note,fontproperties=zh,size=12)
    f.subplots_adjust(left=.08,right=.95,bottom=.11,top=.77,wspace=.3,hspace=.52)
    return f
def save(f,name):
    f.savefig(folder/(name+'.png'),dpi=155,bbox_inches='tight',pad_inches=.32)
    plt.close(f)
def heat(ax,a,xt,yt,title,fmt='.0f',limit=None,log=False,notes=None):
    a=np.asarray(a,dtype=float)
    z=np.log10(a+1) if log else a
    top=limit if limit is not None else max(1,z.max())
    ax.imshow(z,cmap='YlGnBu',aspect='auto',vmin=0,vmax=top)
    ax.set_xticks(range(len(xt)),xt)
    ax.set_yticks(range(len(yt)),yt)
    ax.set_title(title,loc='left')
    ax.tick_params(length=0,pad=6)
    for (i,j),v in np.ndenumerate(a):
        s=format(v,fmt)
        if notes is not None:s+='\n('+str(notes[i,j])+')'
        ax.text(j,i,s,color='white' if z[i,j]>top*.54 else ink,ha='center',va='center',size=10)

def charts():
    summary=table('summary')
    bins=table('bins')
    def bins_for(key,k):
        return [r for r in bins if r['model']==k and r['feature']==key]
    n=int(summary[0]['images'])
    f=page('Query-40   /   三種重播策略的錯誤分布',f'每款模型使用相同的 {n:,} 張新圖。誤差線是 95% Wilson 區間。字母位置和混淆比例以錯字總數為分母。')
    a,b,c,d=f.subplots(2,2).flat
    ppm=np.array([float(r['ppm']) for r in summary])
    low=np.array([float(r['low95']) for r in summary])
    high=np.array([float(r['high95']) for r in summary])
    a.barh(list(arms),ppm,color=colors,height=.58)
    a.errorbar(ppm,range(3),xerr=[ppm-low,high-ppm],fmt='none',color=ink,capsize=5)
    for i,r in enumerate(summary):
        a.text(high[i]+high.max()*.03,i,f"{ppm[i]:.1f}  ({r['errors']})",va='center')
    a.set_xlim(0,high.max()*1.36);a.invert_yaxis();a.set_title('Errors per million   (total errors)',loc='left')
    heat(b,np.array([float(r['pct']) for r in table('position')]).reshape(3,4),list('1234'),list(arms),'Wrong character by position (%)','.1f')
    il=np.array([int(r['il'])/int(r['char_errors'])*100 for r in summary])
    c.barh(list(arms),il,color=colors,height=.58)
    c.barh(list(arms),100-il,left=il,color='#cddce8',height=.58)
    for i,v in enumerate(il):
        c.text(v/2,i,f'{v:.1f}%',ha='center',va='center',color='white')
    c.set_xlim(0,100);c.invert_yaxis();c.set_title('i / l share of all wrong characters (%)',loc='left')
    r=table('confusion')
    common=Counter()
    for item in r:common[item['truth']+'→'+item['pred']]+=int(item['count'])
    keys=[s for s,_ in common.most_common(9)]
    z={(t['model'],t['truth']+'→'+t['pred']):int(t['count']) for t in r}
    heat(d,[[z.get((k,s),0) for s in keys] for k in arms],keys,list(arms),'Top character confusions (counts)')
    save(f,'01-models')
    intersections={r['wrong']:int(r['images']) for r in table('intersections')}
    f=page('哪些圖片會同時難倒多個模型？','左圖的七組互斥，每張錯圖只計一次。右圖以列為分母，顯示該列模型答錯時，欄位模型也答錯的百分比。',14,7)
    a,b=f.subplots(1,2)
    keys=['B','C','D','BC','BD','CD','BCD']
    vals=[intersections[s] for s in keys]
    a.barh(keys,vals,color=colors+['#7b8da4']*3+['#523d89'],height=.65)
    a.bar_label(a.containers[0],padding=5);a.invert_yaxis();a.set_xlim(0,max(vals)*1.18)
    a.set_title(f'Exclusive sets   /   {sum(vals):,} unique errors',loc='left')
    both=lambda i,j:sum(intersections[s] for s in keys if i in s and j in s)
    counts=np.array([[both(i,j) for j in arms] for i in arms])
    heat(b,100*counts/counts.diagonal()[:,None],list(arms),list(arms),'Shared errors, row % (count)','.1f',100,notes=counts)
    save(f,'02-intersections')
    f=page('幾何條件與錯誤率的關聯','數字為各區間錯誤率相對該模型整體的倍數，括號內為錯圖數。顏色使用對數刻度，每個小圖獨立縮放。',17,11)
    for axis,(key,t) in zip(f.subplots(3,2).flat,[
            ('overlap','Max pair overlap (%)'),('covered','Max shared ink per glyph (%)'),
            ('angle','Max angle difference (degrees)'),('size_span','Font size range (pt)'),
            ('spacing','Min origin spacing (px)'),('combo','Middle i/l and j anywhere')]):
        rr=[bins_for(key,k) for k in arms]
        z=np.array([[float(r['lift']) for r in row] for row in rr])
        heat(axis,z,[r['bin'] for r in rr[0]],list(arms),t,'.1f',log=True,
             notes=np.array([[int(r['errors']) for r in row] for row in rr]))
    save(f,'03-geometry')
    f=page('重疊率與相對旋轉角度','橫軸為最大相鄰重疊率 (%)，縱軸為最大相鄰角度差 (°)。顯示區間內每百萬張錯圖數，括號為實際錯圖數。三圖同色階。',19,7)
    f.subplots_adjust(left=.05,right=.98,wspace=.23)
    z=table('angle_overlap')
    limit=np.log10(1+max(float(r['ppm']) for r in z if r['model'] in arms))
    for axis,k in zip(f.subplots(1,3),arms):
        rr=[r for r in z if r['model']==k]
        heat(axis,np.array([float(r['ppm']) for r in rr]).reshape(5,7),[r['overlap'] for r in rr[:7]],
             [r['angle'] for r in rr[::7]],k+'   /   errors per million',',.0f',limit,True,
             np.array([int(r['errors']) for r in rr]).reshape(5,7))
    save(f,'04-angle-overlap')
    f=page('相鄰字母對的風險','列為左字母，欄為右字母。數字是每萬次出現中所在圖片答錯的次數，標示各模型前 8 組。字母對不一定就是錯字所在位置。',22,8)
    f.subplots_adjust(left=.03,right=.98,wspace=.14)
    pairs=table('pairs')
    allrates=[]
    top=[]
    for k in arms:
        rr=[r for r in pairs if r['model']==k]
        def array(key):return np.array([int(r[key]) for r in rr]).reshape(3,26,26).sum(0)
        cnt,total=array('errors'),array('images')
        rate=10000*cnt/total
        allrates.append(rate)
        for pos in rate.ravel().argsort()[::-1][:20]:
            i,j=divmod(pos,26)
            top.append(dict(model=k,pair=abc[i]+abc[j],occurrences=total[i,j],errors=cnt[i,j],per10k=rate[i,j]))
    write(folder/'top_pairs.csv',top)
    vmax=np.log10(1+np.max(allrates))
    for axis,k,rate in zip(f.subplots(1,3),arms,allrates):
        axis.imshow(np.log10(1+rate),cmap='YlGnBu',vmin=0,vmax=vmax)
        axis.set_xticks(range(26),list(abc));axis.set_yticks(range(26),list(abc))
        axis.set_title(k+'   /   errors per 10,000 occurrences',loc='left')
        for pos in rate.ravel().argsort()[::-1][:8]:
            i,j=divmod(pos,26)
            if rate[i,j]>0:
                axis.text(j,i,f'{rate[i,j]:.1f}',fontsize=7,ha='center',va='center',
                          color='white' if np.log10(1+rate[i,j])>vmax*.5 else ink)
    save(f,'05-pairs')
    f=page('哪些條件下三組差距最大？','各列為指定條件下的整串錯誤率，每百萬張計算。右欄是該條件的實際樣本數。各條件可能重疊。',14,8)
    ax=f.subplots()
    keys=['high','extreme','il_j_40','no_il_high','rotated','size9']
    tags=['Overlap ≥ 30%','Overlap ≥ 40%','Middle i/l + j + overlap ≥ 40%','No middle i/l + overlap ≥ 30%','Angle gap ≥ 18°','Size range ≥ 9 pt']
    f.subplots_adjust(left=.29,right=.86)
    for i,k in enumerate(arms):
        rr=[bins_for(key,k)[1] for key in keys]
        v=[float(r['ppm']) for r in rr]
        ax.barh(np.arange(len(rr))+(i-1)*.25,v,height=.22,label=k,color=colors[i])
        ax.bar_label(ax.containers[-1],fmt='%.1f',padding=3,fontsize=9)
    ax.set_yticks(range(len(rr)),tags);ax.invert_yaxis()
    ax.set_xscale('symlog',linthresh=5);ax.set_xlim(0,max(float(bins_for(key,k)[1]['ppm']) for key in keys for k in arms)*3)
    for j,r in enumerate(rr):ax.text(1.02,j,f"n = {int(r['images']):,}",va='center',transform=ax.get_yaxis_transform())
    ax.legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1));ax.set_xlabel('Errors / million (log scale)')
    save(f,'06-strata')

if __name__=='__main__':
    import sys
    folder=dest if '--preview' not in sys.argv else ROOT.parents[1]/'work/bcd-preview'
    charts()
