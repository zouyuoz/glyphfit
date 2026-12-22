from audit_f import measure,write,ROOT,out,Counter,json
from generate import font_sizes
stats=[];detail=[]
for model,folder,end in [('Q40','query40_b64_180k',180000),('N300','qn_b64_300k',300000),('N500','qn_b64_500k',500000)]:
    path=ROOT/'models/hard'/folder
    mix=json.loads((path/'config.json').read_text())['mix']
    progress=list(map(json.loads,(path/'progress.jsonl').open()))
    events=list(map(json.loads,(path/'hard_examples.jsonl').open()))
    print(model,len(events),events[0]['step'],Counter(r['type'] for r in events))
    for lo in sorted({120000,end-60000}):
        rr=[r for r in progress if lo<r['step']<=lo+60000]
        assert len(rr)==30
        for k,q in mix.items():
            sub=[r for r in events if r['source']==k and lo<r['step']<=lo+60000]
            bad=[r for r in sub if r['type']=='error']
            assert len(bad)==sum(r['errors' if k=='normal' else k+'_errors'] for r in rr)
            rows=[]
            for r in bad:
                ov,gap,span,pair=measure(r)
                d=r['clockwise_deg'];s=r['size_pt'];w=r['truth'];sizes=font_sizes(w)
                tilt=any(a>=6 and b<=-5 for a,b in zip(d,d[1:]))
                other=not set(w)&set('il') and any(c in 'nahdfjt' for c in w[1:3])
                covered=(tilt and (ov>=.3 or (ov>=.2 and other))) or gap>=18 or (span>=9 and min(s)==min(sizes) and max(s)==max(sizes))
                assert covered or k=='normal'
                rows.append(dict(model=model,end=lo+60000,source=k,index=r['sample_index'],truth=w,pred=r['prediction'],pair=pair,overlap=ov,covered=covered))
            detail.extend(rows)
            stats.append(dict(model=model,end=lo+60000,source=k,n=q*60000,errors=len(rows),near=len(sub)-len(rows),high=sum(x['overlap']>=.3 for x in rows),il=sum('i>l' in x['pair'] or 'l>i' in x['pair'] for x in rows),outside=sum(not x['covered'] for x in rows),mm=sum('mm' in x['truth'] for x in rows)))
            if k=='normal':print(stats[-1],Counter(''.join(sorted(x['pair'].split('>'))) for x in rows).most_common(7))
write('nano_training.csv',stats);write('nano_detail.csv',detail)
