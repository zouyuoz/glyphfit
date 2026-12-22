"""Compare inferred origins after generation, keeping every fifth word for validation."""
import csv,json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from gd_spacing import glyph
from run import ROOT,save
src=ROOT/'generator_results/20261220-010039-280775'
dst=src.with_name(src.name+'-gd')
def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))
def indexed(path):
    return {(r['word'],r['file']):r for r in read(path/'scores.csv')}
old,new=indexed(src),indexed(dst)
assert old.keys()==new.keys()
hold=set(sorted({w for w,f in new})[::5])
ref=defaultdict(list)
for r in read(ROOT/'distribution_latest/letters.csv'):
    ref[Path(r['file']).with_suffix('.png').as_posix()].append(round(float(r['anchor_x'])))
rows=[]
keys=defaultdict(set)
for (w,f),r in new.items():
    xs=ref[w+'/'+f]
    prev=json.loads(old[w,f]['integer_x'])
    cur=json.loads(r['integer_x'])
    assert cur==json.loads(r['raw_x'])==json.loads(r['gd_x'])
    for j,(deg,em) in enumerate(json.loads(r['integer_angle_em'])[:3]):
        pt=round(em*.75)
        actual=xs[j+1]-xs[j]
        keys[w[j],pt,deg].add(actual)
        rows.append(dict(word=w,file=f,split='validation' if w in hold else 'development',
                         position=j+1,letter=w[j],deg=deg,em=em,pt=pt,reference=actual,
                         v2=prev[j+1]-prev[j],fractional_pt=glyph(w[j],em*.75,deg)-2,
                         gd=cur[j+1]-cur[j]))
save(dst/'spacing.csv',rows)
print('unique keys, conflicts',len(keys),sum(len(v)>1 for v in keys.values()))
for label in ['development','validation','all']:
    a=[r for r in rows if label=='all' or r['split']==label]
    print(label,len(a),{k:sum(r[k]==r['reference'] for r in a) for k in ['v2','fractional_pt','gd']})
    group={r['word'] for r in a}
    print({k:mean(float(r[k]) for (w,f),r in new.items() if w in group) for k in ['raw','integer','gd']})
print(sorted((float(r['gd']),w,f) for (w,f),r in new.items())[:5])

# Separate post-hoc diagnostic. Never replace a prediction in the replay scores.
from gd_spacing import origins,render
from PIL import Image
import numpy as np
exact=0
for (w,f),r in new.items():
    target=np.array(Image.open(ROOT/'targets'/w/f).convert('RGB'))
    pred=np.array(Image.open(dst/'gd'/w/f).convert('RGB'))
    exact+=int(np.array_equal(target,pred))
print('RGB identical before diagnostic',exact)
w,f='wqji','img_0015.png'
target=np.array(Image.open(ROOT/'targets'/w/f).convert('RGB'))
values=json.loads(new[w,f]['gd_angle_em'])
# Explore nearby discrete combinations for the overlapping final pair.
for a in (10,9):
    for s in (47,48,46):
        for b in range(-8,6):
            for t in range(30,51):
                v=values[:2]+[[a,s*4/3],[b,t*4/3]]
                x=origins(w,v)
                im=render(w,v,x)
                if np.array_equal(im,target):
                    detail=dict(word=w,file=f,angle_pt=[[angle,round(.75*em)] for angle,em in v],x=x,RGB_exact=True)
                    print(detail)
                    (dst/'diagnostic.json').write_text(json.dumps(detail,indent=2))
                    Image.fromarray(im).save(dst/'diagnostic.png')
                    raise SystemExit(0)
raise RuntimeError('No exact match in diagnostic search')
