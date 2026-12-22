from pathlib import Path
import numpy as np, csv,json,sys,os
root=Path(__file__).resolve().parent
run='20261219-195729-164671'
folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root.parent/'glyphfit/results'/run/'4d'
os.chdir(root)
rows=[]
for f in sorted(folder.rglob('*.json')):
    d=json.loads(f.read_text())
    assert d['fields']==['tx_px','ty_px','angle_rad','log_scale'] and len(d['word'])==len(d['values'])==4
    assert d['word']==f.parent.name
    for pos,(ch,(x,y,a,s)) in enumerate(zip(d['word'],d['values']),1):
        rows.append([str(f.relative_to(folder)),pos,ch,d['IoU'],x,y,np.degrees(a),100*np.exp(s)])
X=np.array([r[4:] for r in rows])
assert np.isfinite(X).all()
iou=np.array([r[3] for r in rows])
good=iou>=.99
delta=X-X.round()
from fontTools.ttLib import TTFont
from fontTools.pens.boundsPen import BoundsPen
font=TTFont(root.parent/'glyphfit/assets/SpicyRice-Regular.ttf')
glyphs=font.getGlyphSet()
def glyph(c):
    name=font.getBestCmap()[ord(c)]
    p=BoundsPen(glyphs)
    glyphs[name].draw(p)
    x0,y0,x1,y1=p.bounds
    em=font['head'].unitsPerEm
    return (30*em/(y1-y0) if c in 'onx' else 50), (x0+x1)/2/em,glyphs[name].width/em
info=np.array([glyph(r[2]) for r in rows])
size=X[:,3]*info[:,0]/100
cap=np.isclose(abs(np.log(X[:,3]/100)),.24,atol=1e-6)
valid=good&~cap
words=np.array([r[0].split('/')[0] for r in rows])
pivot=np.array([28,49,70,91]*(len(rows)//4))
a=np.deg2rad(X[:,2]);k=X[:,3]/100
dx=-info[:,0]*info[:,1]
px=pivot+X[:,0]+k*(dx*np.cos(a)-14.5*np.sin(a))+.5
py=50+X[:,1]+k*(dx*np.sin(a)+14.5*np.cos(a))
def export():
    with open('letters.csv','w') as f:
        w=csv.writer(f);w.writerow(['file','position','letter','IoU','tx_px','ty_px','angle_deg','scale_pct','angle_signed_residual_deg','scale_signed_residual_pp','at_bound','effective_em_px','em_signed_residual_px','anchor_x','baseline_y','reliable'])
        for i,r in enumerate(rows):w.writerow([*r,*delta[i,2:],int(cap[i]),size[i],size[i]-round(size[i]),px[i],py[i],int(valid[i])])
    with open('summary.csv','w') as f:
        w=csv.writer(f);w.writerow(['subset','parameter','n','mean','sd_population','min','p05','median','p95','max','median_abs_integer_distance','within_0.1','within_0.2'])
        for label,m in [('all',iou>0),('IoU_ge_99',good),('IoU_ge_99_not_capped',valid)]:
            for name,v in zip(['tx_px','ty_px','angle_deg','scale_pct','em_px'],[*X.T,size]):
                u=v[m];e=abs(u-u.round())
                w.writerow([label,name,len(u),u.mean(),u.std(),*np.percentile(u,[0,5,50,95,100]),np.median(e),sum(e<=.1),sum(e<=.2)])
    with open('by_word.csv','w') as f:
        w=csv.writer(f);w.writerow(['word','images','IoU_mean','n_letters','n_capped','n_reliable','rounded_em_px_counts_reliable'])
        for word in sorted(set(words)):
            m=words==word
            values,counts=np.unique(size[valid&m].round().astype(int),return_counts=True)
            w.writerow([word,m.sum()//4,iou[m].mean(),m.sum(),(m&cap).sum(),(m&valid).sum(),' '.join(f'{i}x{n}' for i,n in zip(values,counts))])
def plots():
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    import matplotlib.ticker as mt
    tc=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':tc.get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b1c0c7','axes.axisbelow':True,'font.size':11,'text.color':'#163448','axes.labelcolor':'#334d62','xtick.color':'#334d62','ytick.color':'#334d62'})
    teal,orange,blue='#007c80','#e58a38','#3665a1'
    fig,axes=plt.subplots(2,2,figsize=(13.5,8),dpi=165)
    fig.subplots_adjust(left=.066,right=.975,bottom=.09,top=.82,hspace=.49,wspace=.16)
    fig.text(.047,.932,'四字母變形參數分布',weight='bold',fontsize=21)
    fig.text(.048,.875,'130 張圖  /  520 個字母     ·     每個字母計一次，柱高為次數     ·     直方圖使用原始估計值，未先取整數',fontsize=11)
    specs=[('水平位移  tx','px',np.arange(-18.5,6,1)),('垂直位移  ty','px',np.arange(-6.5,11,1)),('旋轉角度','度',np.arange(-30.125,17.25,.25)),('縮放倍率','%',np.arange(78.375,127.75,.25))]
    for j,(ax,(title,unit,edges)) in enumerate(zip(axes.flat,specs)):
        v=X[:,j]
        ax.hist([v[good],v[~good]],bins=edges,stacked=True,color=[teal,orange],label=['IoU ≥ 99%  (448)','IoU < 99%  (72)'])
        ax.set_xlim(edges[0],edges[-1]);ax.grid(axis='y',color='#e5edf0');ax.set_title(title+'  ('+unit+')',loc='left',fontsize=14,pad=11)
        ax.set_title('平均 %.2f   ·   中位數 %.2f'%(v.mean(),np.median(v)),loc='right',fontsize=10,pad=11)
        ax.yaxis.set_major_locator(mt.MaxNLocator(integer=True,nbins=5))
        ax.tick_params(length=0,pad=5)
        if j==2:ax.set_xticks(np.arange(-30,16,5))
        if j==3:ax.set_xticks(np.arange(80,128,5))
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.976,.973),frameon=False,ncol=2)
    fig.text(.05,.018,'縮放兩端包含 45 筆受限估計值。角度及縮放的組距分別為 0.25 度與 0.25 個百分點。',fontsize=10)
    fig.savefig('histograms.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.5),dpi=165)
    fig.subplots_adjust(left=.054,right=.98,bottom=.23,top=.69,wspace=.18)
    fig.text(.043,.872,'估計值離最近的整數有多遠？',fontsize=20,weight='bold')
    fig.text(.044,.782,'只看 IoU ≥ 99% 且縮放未碰到上下限的 443 個字母。橫軸為估計值減最近整數，縱軸為字母數。',fontsize=11)
    for ax,(v,title,col) in zip(axs,[(X[:,2],'旋轉角度（度）',teal),(X[:,3],'縮放（百分點）',orange),(size,'等效字級（px/em）',blue)]):
        u=v[valid];d=u-u.round()
        ax.hist(d,bins=np.linspace(-.5,.5,42),color=col,rwidth=.92)
        ax.axvline(0,color='#1a3543',lw=1,ls='--');ax.set_xlim(-.5,.5)
        ax.set_title(title,loc='left',pad=8,fontsize=13)
        ax.set_xlabel('絕對偏差中位數  %.3f'%np.median(abs(d)),labelpad=8)
        ax.set_xticks([-.5,-.25,0,.25,.5]);ax.grid(axis='y',color='#e5edf0')
    fig.savefig('integer_check.png');plt.close(fig)
if __name__=='__main__':export();plots()
