import numpy as np, csv
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
def records(f):return list(csv.DictReader(open(f)))
def save(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
base=records('scores.csv')
prior=records('prior.csv')
assert len(base)==len(prior)==40 and all((x['word'],x['file'],x['IoU'])==(y['word'],y['file'],y['IoU']) for x,y in zip(base,prior))
ids=[r['word']+'/'+r['file'] for r in base]
ref=np.array([float(r['IoU']) for r in base])
runs={'full':ref}
for f in sorted(Path('runs').glob('*.npz')):
    d=np.load(f);assert list(d['names'])==ids
    runs[f.stem]=d['iou'].astype(float)
    if f.stem in ['four','five','affine','calibrated']:
        for i,name in enumerate(ids):
            test=np.asarray(Image.open(f.stem+'/'+name))[:,:,0]>128
            assert test.any()
summary=[]
for key,v in runs.items():
    summary.append(dict(method=key,mean_IoU_pct=v.mean()*100,drop_pp=100*(ref-v).mean(),min_pct=100*v.min(),median_pct=100*np.median(v),at_least_99=int((v>=.99).sum()),worst_file=ids[v.argmin()]))
save('comparison.csv',summary)
save('per_image.csv',[dict(file=name,**{k:v[i] for k,v in runs.items()}) for i,name in enumerate(ids)])
pos=records('positions.csv')
assert len(pos)==1280 and max(abs(float(x['base'])-ref[ids.index(x['image'])]) for x in pos)<.001
params=['tx','ty','scale','rotation','aspect','shear','px','py']
labels=['Horizontal shift','Vertical shift','Scale','Rotation','Aspect','Shear','Perspective X','Perspective Y']
fig,axes=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[1,1.1]})
a,b=axes
v=np.array([100*(ref-runs['no_'+key]).mean() for key in params])
a.barh(range(8),v,color=['#087369']*4+['#de8632']+['#6d8596']*3,height=.66)
for i,x in enumerate(v):a.text(max(0,x)+.5,i,f'{x:.3f}',va='center',fontsize=10)
a.set_xlim(-.05,max(v)*1.28);a.set_yticks(range(8),labels);a.invert_yaxis()
a.set_xlabel('Mean IoU loss (percentage points)',labelpad=12)
a.set_title('Remove one type, refit the rest',loc='left',pad=13,weight='bold')
arr=np.array([[np.mean([float(r['drop_pp']) for r in pos if r['parameter']==k and int(r['position'])==j]) for j in range(1,5)] for k in params])
b.imshow(np.log1p(arr),cmap='GnBu',aspect='auto')
for i in range(8):
    for j in range(4):
        x=arr[i,j];b.text(j,i,f'{x:.3f}',ha='center',va='center',color='white' if x>6 else '#143449')
b.set_yticks(range(8),labels);b.set_xticks(range(4),['1st','2nd','3rd','4th'])
b.set_xlabel('Letter position  •  IoU loss (pp)',labelpad=12)
b.set_title('Remove one value, no refitting',loc='left',pad=13,weight='bold')
for ax in axes:
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
fig.suptitle('Four-letter reconstruction   /   40 targets   /   No CNN',fontsize=16,weight='bold')
fig.tight_layout(pad=1.6)
fig.savefig('importance.png',dpi=160)
