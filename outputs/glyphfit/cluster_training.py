"""Run from repository root with numpy, Pillow, sklearn, matplotlib and libgd."""
import csv,json,random
from collections import Counter
from pathlib import Path
import numpy as np
from hard_features import mask,clip
from generate import ROOT,origins,font_sizes
from split_ocr import vocabulary

repo=ROOT.parents[1]
out=repo/'reports/training-clusters'
out.mkdir(parents=True,exist_ok=True)
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def features(w,p,d,x):
    m=[(mask(c,t,a)<<u)>>32&clip for c,t,a,u in zip(w,p,d,x)]
    area=[u.bit_count() for u in m]
    ov=[(m[i]&m[i+1]).bit_count()/min(area[i:i+2]) for i in range(3)]
    gap=[abs(a-b) for a,b in zip(d,d[1:])]
    return [max(ov),sum(p)/4,max(p)-min(p),max(gap),min(area),max(area)/min(area),min(b-a for a,b in zip(x,x[1:])),sum(abs(a) for a in d)/4,
            'mm' in w,any(c in 'il' for c in w[1:3]),'j' in w,'i' in w or 'l' in w,any(a==b for a,b in zip(w,w[1:])),*ov]
cols=['overlap','mean_pt','span_pt','gap_deg','min_ink','ink_ratio','min_dx','mean_abs_deg','mm','middle_il','j','any_il','repeat','ov12','ov23','ov34']
def control():
    words=vocabulary('train');rng=random.Random(415102)
    for _ in range(200000):
        w=rng.choice(words);s=font_sizes(w)
        p=[rng.choice(s) for _ in w];d=[rng.randint(-10,10) for _ in w]
        yield features(w,p,d,origins(w,[(a,t*4/3) for a,t in zip(d,p)]))
def prepare():
    rows=[];X=[];inventory=[];rates=Counter();keys=set()
    for path in sorted(repo.rglob('hard_examples.jsonl')):
        if path.is_symlink():continue
        folder=path.parent;main=folder.is_relative_to(ROOT/'models')
        events=list(map(json.loads,path.open()))
        bad=[r for r in events if r['type']=='error']
        inventory.append(dict(file=str(path.relative_to(repo)),events=len(events),errors=len(bad),scope='train' if main else 'smoke'))
        if not bad:continue
        if main:
            cfg=json.load((folder/'config.json').open());end=cfg['steps']
            # Use full 2k blocks only for denominator-backed comparisons.
            logs=list(map(json.loads,(folder/'progress.jsonl').open()))
            start=((events[0]['step']-1)//2000+1)*2000
            for kind,n in cfg['mix'].items():
                sub=[r for r in logs if r['step']>start]
                num=sum(r['errors' if kind=='normal' else kind+'_errors'] for r in sub)
                assert num==sum(r['source']==kind and r['step']>start for r in bad),(folder,num)
                rates[kind,'n']+=(end-start)*n;rates[kind,'e']+=num
        for r in bad:
            w=r['truth'];p=r['size_pt'];d=r['clockwise_deg'];x=r['x']
            X.append(features(w,p,d,x))
            keys.add((w,*p,*d,*x)) if main else None
            rows.append((folder.name if main else 'smoke',r['source'],r['step']/end if main else 0,w,r['prediction']))
    legacy=json.load((ROOT/'models/focus/hard.json').open())
    for w,j,p,d,_,margin in legacy:
        if margin<0:
            X.append(features(w,p,d,origins(w,[(a,t*4/3) for a,t in zip(d,p)])))
            rows.append(('legacy','mined',0,w,''))
    save('inventory',inventory)
    save('rates',[dict(source=k,images=rates[k,'n'],errors=v,ppm=round(1e6*v/rates[k,'n'],2)) for (k,j),v in rates.items() if j=='e'])
    print('unique',len(keys),len(rows),flush=True)
    np.savez(repo/'work/cluster_input.npz',X=np.array(X),rows=np.array(rows),ctrl=np.array(list(control())),unique=len(keys))
if __name__=='__main__':prepare()
