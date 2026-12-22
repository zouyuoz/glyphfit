import json,csv
from collections import Counter
from hard_features import ROOT,mask,clip
out=ROOT.parents[1]/'reports/f-audit'
out.mkdir(exist_ok=True,parents=True)
def write(name,data):
 with (out/name).open('w') as f:
    w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def measure(r):
 w=r['truth']; p=r['size_pt']; d=r['clockwise_deg']; xs=r['x']
 m=[((mask(c,t,v)<<u)>>32)&clip for c,t,v,u in zip(w,p,d,xs)]
 ov=max((u&v).bit_count()/min(u.bit_count(),v.bit_count()) for u,v in zip(m,m[1:]))
 gap=max(abs(u-v) for u,v in zip(d,d[1:]))
 pair=','.join(c+'>'+v for c,v in zip(w,r['prediction']) if c!=v)
 return ov,gap,max(p)-min(p),pair
if __name__=="__main__":
    stats=[]; details=[]
    for model,stem,start,end in [('F20','f20k',10000,20000),('F50','f50k',40000,50000),('F180','b64_180k',6000,180000)]:
     folder=ROOT/'models/hard'/('query40_'+stem)
     config=json.load(open(folder/'config.json'));mix=config['mix']
     progress=list(map(json.loads,open(folder/'progress.jsonl')))
     path=folder/'hard_examples.jsonl'
     logs=list(map(json.loads,open(path))) if path.exists() else []
     if logs: print(model,len(logs),logs[0]['step'],logs[-1]['step'])
     windows=[(start,end)] if model!='F180' else [(6000,40000),(40000,80000),(80000,120000),(120000,150000),(150000,180000),(120000,180000),(170000,180000)]
     for r in logs:
        if r['step']<=start:continue
        ov,gap,span,pair=measure(r)
        details.append(dict(model=model,step=r['step'],index=r['sample_index'],source=r['source'],type=r['type'],truth=r['truth'],prediction=r['prediction'],confusion=pair,overlap=ov,angle_gap=gap,size_span=span,margin=r['margin']))
     for lo,hi in windows:
        rr=[r for r in progress if lo<r['step']<=hi]
        for k,q in mix.items():
            n=(hi-lo)*q
            e=sum(r['errors' if k=='normal' else k+'_errors'] for r in rr)
            sub=[r for r in details if r['model']==model and r['source']==k and lo<r['step']<=hi]
            bad=[r for r in sub if r['type']=='error']
            if logs:assert len(bad)==e,(model,k,lo,len(bad),e)
            stats.append(dict(model=model,start=lo,end=hi,source=k,n=n,errors=e,ppm=e*1e6/n,near=len(sub)-e if logs else '',il=sum('i>l' in r['confusion'] or 'l>i' in r['confusion'] for r in bad) if logs else '',high=sum(r['overlap']>=.3 for r in bad) if logs else ''))
            if model=='F180' and lo==120000 and hi==180000:print(k,Counter(r['confusion'] for r in bad).most_common(7))
    write('training.csv',stats);write('training_detail.csv',details)
