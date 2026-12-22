from pathlib import Path
import numpy as np
import csv
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
steps=np.array([0,5,10,30,50,100,300,1000])
def write(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def synthetic(n=16):
    result={}
    summary=[]
    for seed in [0,17]:
        runs=[dict(np.load(f'runs/{seed}_{j}.npz')) for j in range(n)]
        assert all(np.array_equal(r['steps'],steps) for r in runs)
        data={key:np.concatenate([r[key] for r in runs],1) for key in ['iou','bf','mse']}
        assert np.all(np.diff(data['mse'],axis=0)<=1e-7)
        data['time']=np.stack([r['time'] for r in runs],1)
        data['total']=data['time'].sum(1)
        result[seed]=data
        for i,step in enumerate(steps):
            a=data['iou'][i]
            summary.append(dict(seed=seed,steps=step,n=len(a),IoU=a.mean(),IoU_p05=np.quantile(a,.05),BF1=data['bf'][i].mean(),
                MSE=data['mse'][i].mean(),below95=int((a<.95).sum()),below99=int((a<.99).sum()),
                total_seconds=data['total'][i],batch64_median_ms=np.median(data['time'][i])*1000,
                amortized_ms=data['total'][i]*1000/len(a)))
    write('synthetic.csv',summary)
    rows=[]
    for i,s in enumerate(steps):
        delta=result[17]['iou'][i]-result[0]['iou'][i]
        rows.append(dict(steps=s,mean_delta=delta.mean(),cnn_better=int((delta>0).sum()),tie=int((delta==0).sum()),identity_better=int((delta<0).sum()),cnn_ahead_by_1pp=int((delta>.01).sum()),identity_ahead_by_1pp=int((delta<-.01).sum())))
    write('paired.csv',rows)
    rows=[]
    for i,step in enumerate(steps):
        pick=result[17]['mse'][i]<result[0]['mse'][i]
        vals=np.where(pick,result[17]['iou'][i],result[0]['iou'][i])
        rows.append(dict(steps=step,mean_iou=vals.mean(),minimum_iou=vals.min(),below95=int((vals<.95).sum()),cnn_chosen=int(pick.sum())))
    write('dual_start.csv',rows)
    return result
def real():
    d=np.genfromtxt('real/times.csv',names=True,delimiter=',')
    rows=[]
    for seed in np.unique(d['seed']).astype(int):
        for step in steps:
            a=d[(d['seed']==seed)&(d['steps']==step)]
            rows.append(dict(seed=seed,steps=step,IoU=a['iou'].mean(),BF1=a['bf1'].mean(),MSE=a['mse'].mean(),
                             median_ms=np.median(a['ms']),p25_ms=np.quantile(a['ms'],.25),p75_ms=np.quantile(a['ms'],.75)))
    write('baxo.csv',rows)
    return {seed:{key:np.array([r[key] for r in rows if r['seed']==seed]) for key in rows[0]} for seed in [0,17,29,41]}
def chart(s,r):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                         'axes.grid':True,'grid.color':'#e3e9ee','axes.axisbelow':True,'text.color':'#19364a',
                         'axes.labelcolor':'#36566b','ytick.color':'#36566b','xtick.color':'#36566b','font.size':10})
    fig,ax=plt.subplots(2,2,figsize=(12,7.6),dpi=150)
    for seed,name,color in [(0,'Identity','#cf632b'),(17,'CNN  /  seed 17','#007c83')]:
        style=dict(color=color,marker='o' if seed==0 else 's',ms=5,lw=2.1,label=name)
        vals=[s[seed]['iou'].mean(1),s[seed]['mse'].mean(1),r[seed]['IoU'],r[seed]['median_ms']]
        for a,v in zip(ax.flat,vals):
            a.plot(steps+1,v,**style)
        ax[1,1].fill_between(steps+1,r[seed]['p25_ms'],r[seed]['p75_ms'],color=color,alpha=.16)
    for i,(a,title) in enumerate(zip(ax.flat,['Synthetic   /   Mean foreground IoU','Synthetic   /   Mean pixel MSE','baxo   /   Foreground IoU','baxo   /   Single image latency (ms)'])):
        a.set_xscale('log')
        a.set_xticks(steps+1,[str(v) for v in steps])
        a.minorticks_off()
        a.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
        if i%2==0:a.yaxis.set_major_formatter(PercentFormatter(1))
        else:a.set_yscale('log')
        a.tick_params(length=0,pad=7)
        if i>=2:a.set_xlabel('Adam updates  ·  log(steps + 1)')
    fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.105,wspace=.23,hspace=.45)
    fig.text(.06,.945,'Four-letter reconstruction   /   120 × 100 px',weight='bold',fontsize=18)
    fig.text(.06,.898,'1,024 matched synthetic targets     •     Native baxo image     •     Latency shown as median and interquartile range over 7 runs',fontsize=10)
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.97,.983))
    fig.savefig('convergence.png')
    plt.close(fig)
def gallery(r):
    im=Image.new('RGB',(1090,493),'#f0f5f9')
    pen=ImageDraw.Draw(im)
    font=font_manager.findfont('DejaVu Sans')
    def label(x,y,s,size=18):
        pen.text((x,y),s,font=ImageFont.truetype(font,size),fill='#16354b')
    label(20,15,'baxo    /    Full 120 × 100 image',24)
    for k,seed in enumerate([0,17]):
        y=86+198*k
        label(18,y+55,['Identity','CNN'][k])
        for j,step in enumerate([0,10,30,100,1000]):
            x=104+162*j
            if not k:label(x,55,f'{step} steps',16)
            im.paste(Image.open(f'real/{seed}_{step}.png').resize((156,130),Image.Resampling.NEAREST),(x,y))
            label(x+19,y+137,f"IoU  {100*r[seed]['IoU'][np.where(steps==step)[0][0]]:.2f}%",16)
    label(914,55,'Target',16)
    for yy in [86,284]:im.paste(Image.open('baxo.png').resize((156,130),Image.Resampling.NEAREST),(914,yy))
    im.save('baxo_progress.png')
if __name__=='__main__':
    s=synthetic()
    r=real()
    chart(s,r)
    gallery(r)
