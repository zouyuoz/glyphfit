from train import *
from preview import tile,canvas
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'font.size':10,'figure.dpi':130})
colors=['#2864bd','#e27939','#028478','#8653bc']
chars='abcdefghijklmnopqrstuvwxyz'
def preview(path,d):
    im,label=canvas(862,610)
    for j,s in enumerate(['Source','Target','Prediction','Abs. diff.','True grid','Pred. grid']): label(14+139*j,14,s,16)
    for row,k in enumerate([0,8,14,22]):
        src=bank[d['idx'][k]][None]
        gt,pred=[t.tensor(d[key][k]) for key in ['gt','pred']]
        a,b=[warp(src,H[None]) for H in [gt,pred]]
        diff=Image.fromarray(((a-b).abs().squeeze().numpy()*255).astype('uint8'))
        for j,img in enumerate([rgb(src),rgb(a),rgb(b),diff,tile(gt),tile(pred)]):
            im.paste(img,(14+139*j,50+row*139))
    im.save(path/'comparison.png')

def save(fig,path):
    fig.tight_layout(pad=1.4)
    fig.savefig(path,bbox_inches='tight')
    plt.close(fig)

def report(root):
    groups=defaultdict(list)
    rows=[]
    ref=None
    for f in sorted(Path(root).glob('*/test.json')):
        path=f.parent
        m,l,seed=path.name.split('_')
        r=json.loads(f.read_text())
        rows.append(dict(method=m,loss=l,seed=seed,**r))
        d=dict(np.load(path/'pred.npz'))
        if ref is None: ref=d
        assert np.array_equal(d['gt'],ref['gt']) and np.array_equal(d['idx'],ref['idx'])
        hist=np.genfromtxt(path/'history.csv',delimiter=',',names=True)
        groups[m,l].append((r,d,hist))
        preview(path,d)
    with open(root+'/runs.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with open(root+'/summary.csv','w') as f:
        w=csv.writer(f)
        keys=['grid','corner','median','p95','pixel','invalid','seconds']
        w.writerow(['method','loss','n']+[k+s for k in keys for s in ['_mean','_sd']])
        for (m,l),runs in groups.items():
            vals=np.array([[r[k] for k in keys] for r,_,_ in runs])
            w.writerow([m,l,len(runs)]+np.stack([vals.mean(0),vals.std(0,ddof=int(len(runs)>1))],1).flatten().round(6).tolist())
            fig,ax=plt.subplots(2,3,figsize=(13,6.6))
            fig.suptitle(f'{m}  /  {l}    •    {len(runs)} run(s)',fontweight='bold')
            for r,d,h in runs:
                for j,key in enumerate(['train','val','grid','corner']):
                    a=ax[0,max(0,j-1)]
                    a.plot(h['step'],h[key],color=colors[j],alpha=.68,label=key)
                    a.set_yscale('log')
                ax[1,1].hist(d['error'],bins=35,alpha=.38)
                H=t.tensor(d['gt'])
                pts=grid(9,H)
                mag=(project(H,pts)-pts).norm(dim=-1).mean(1)*63.5
                ax[1,2].scatter(mag,d['error'],s=2,alpha=.12)
            ax[0,0].legend(ax[0,0].lines[:2],['Train batch','Validation'])
            err=np.mean([d['error'] for _,d,_ in runs],0)
            per=[err[ref['idx']==i].mean() for i in range(26)]
            ax[1,0].bar(list(chars),per,color=colors[2])
            for a,title in zip(ax.flat,['Loss vs. step','Validation grid (px)','Validation corners (px)','Test grid by letter (px)','Test grid (px) / count','Motion (px) vs. grid error (px)']): a.set_title(title)
            save(fig,f'{root}/{m}_{l}.png')
    return groups

def compare(g):
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for a,key in zip(axes,['grid','corner']):
        for j,m in enumerate(names):
            v=np.array([[r[key] for r,_,_ in g[m,l]] for l in ['mse','std','grid']])
            a.bar(np.arange(3)+(j-1.5)*.2,v.mean(1),.19,yerr=v.std(1,ddof=1),capsize=3,label=m,color=colors[j])
        a.set_xticks(range(3),['Param MSE','Std. MSE','Grid loss'])
        a.set_title('Mean '+key+' error (px)')
        a.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Spicy Rice   /   1,300 test pairs   •   mean ± 1 SD across 3 seeds',fontweight='bold')
    fig.tight_layout(rect=[0,.08,1,1])
    fig.savefig('comparison.png')
    plt.close(fig)
if __name__=='__main__':
    bank=glyphs()
    compare(report('phase1'))
    for folder in ['phase2','target','holdout','pilot']: report(folder)
