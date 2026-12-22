from pathlib import Path
import json,csv,numpy as np, matplotlib.pyplot as plt
root=Path('models/tiny/query300k')
out=Path('../../reports/query300k')
out.mkdir(exist_ok=True,parents=True)
dest=root/'million_728613059'
rows=list(csv.DictReader((dest/'accuracy.csv').open()))
ids=np.load(dest/'ids.npy')
assert np.array_equal(ids[0],np.load(root.parent/'overnight01/million_728613059/ids.npy',mmap_mode='r')[0])
err=(ids[1:]!=ids[0]).any(2)
print('Union / shared',err.any(0).sum(),err.all(0).sum())
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
names=[]
for i,r in enumerate(rows):
 name=r['model'];names.append(name)
 p=list(map(json.loads,(root/name/'progress.jsonl').open()))
 z=[v['step'] for v in p if v['val_errors']==0]
 r.update(best_step=json.loads((root/name/'best.json').read_text())['step'],first_perfect=min(z),perfect=len(z),late_perfect=sum(s>250000 for s in z),unique_errors=int((err[i]&(err.sum(0)==1)).sum()))
 a.plot([v['step']/1000 for v in p],[v['val_errors'] for v in p],label=name,lw=1.4,alpha=.85)
a.set_yscale('symlog',linthresh=1);a.set(xlabel='Training steps (thousands)',ylabel='Errors per 100,000 images',title='Fixed validation set');a.legend(fontsize=8);a.grid(alpha=.15)
bars=b.barh(names,[int(r['errors']) for r in rows],color='#087e82');b.invert_yaxis();b.bar_label(bars,padding=4);b.margins(x=.15);b.set_title('Best ONNX · errors per 1,000,000 test images')
fig.savefig(out/'comparison.png',dpi=160)
with (out/'results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
