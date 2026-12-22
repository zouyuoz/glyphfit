import csv,numpy as np,json
from pathlib import Path
R=Path('results/20261220-002840-524792')
out=Path('batch_review');out.mkdir(exist_ok=True)
def rows(f):return list(csv.DictReader(open(f)))
def save(f,data):
    with open(out/f,'w') as h:
        w=csv.DictWriter(h,fieldnames=data[0]);w.writeheader();w.writerows(data)
data=rows(R/'scores.csv')
groups={}
detail=[]
for r in data:
    word=r['word']
    row=dict(word=word,file=r['file'])
    for d in ['4','5']:
        f=(R/(d+'d')/word/r['file']).with_suffix('.json')
        x=json.load(open(f))
        assert abs(float(r['IoU_'+d])-x['IoU'])<1e-8
        a=np.array(x['values'])
        row.update({d+'d_'+k:v for k,v in dict(iou=x['IoU'],small=int((a[:,3]<-.23999).sum()),large=int((a[:,3]>.23999).sum()),tx=int((abs(a[:,0])>19.999).sum()),ty=int((abs(a[:,1])>19.999).sum()),angle=int((abs(a[:,2])>.51999).sum())).items()})
    groups.setdefault(word,[]).append(row)
    if min(row['4d_iou'],row['5d_iou'])<=.94:detail.append(row)
save('below94.csv',sorted(detail,key=lambda r:r['4d_iou']))
summary=[]
for word,g in groups.items():
    s=dict(word=word,n=len(g))
    for d in ['4d_','5d_']:
        v=np.array([r[d+'iou'] for r in g])
        s.update({d+'mean':v.mean(),d+'min':v.min(),**{d+'le'+str(n):sum(v<=n/100) for n in (94,93,90,80)}})
        for k in ['small','large','tx','ty','angle']:s[d+k]=sum(r[d+k]>0 for r in g)
    summary.append(s)
summary.sort(key=lambda r:r['4d_mean'])
save('groups.csv',summary)
def lookup(key):
    return {(x['word'],x['file']):float(x['IoU_4']) for x in rows(Path('../../work')/key/'scores.csv')}
B=lookup('b256')
old={(x['word'],x['file']):float(x['IoU_4']) for x in data}
print('batch delta',np.mean([B[k]-old[k] for k in B]),max(abs(B[k]-old[k]) for k in B))
for d in ['4d_','5d_']:
    low=[r for r in detail if r[d+'iou']<=.94]
    print(d,len(low),sum(any(r[d+k] for k in ['small','large']) for r in low),sum(r[d+'tx']>0 for r in low))
if Path('../../work/blayout/summary.csv').exists():
    W,L=lookup('bwide'),lookup('blayout')
    result=[]
    for s in summary:
        w=s['word']
        if min(s['4d_mean'],s['5d_mean'])>.94:continue
        ids=[k for k in B if k[0]==w]
        assert len(ids)==s['n']
        result.append(dict(word=w,n=len(ids),**{label:np.mean([v[k] for k in ids]) for label,v in [('original',old),('mixed',B),('wide',W),('layout',L)]},layout_min=min(L[k] for k in ids),layout_99=sum(L[k]>=.99 for k in ids)))
    save('diagnosis.csv',result)
    save('paired.csv',[dict(word=k[0],file=k[1],original=old[k],batch=B[k],wide=W[k],layout=L[k]) for k in sorted(B)])
    for key in (old,B,W,L):
        vals=np.array([key[k] for k in B if k[0] in {r['word'] for r in result}])
        print(len(vals),vals.mean(),vals.min(),(vals>=.99).sum(),(vals<=.94).sum())
