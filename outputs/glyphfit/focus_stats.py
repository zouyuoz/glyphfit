"""Exact paired comparisons. A positive change means fewer incorrect images."""
from math import comb
from focus_eval import out,write,csv

rows=list(csv.DictReader((out/'errors.csv').open()))
results=[]
for group in ['original100k','fresh100k','combined']:
    data=[r for r in rows if r['group']==group or group=='combined']
    for source,target in [('original','control'),('original','mixed'),('control','mixed')]:
        for category in ['all','focus','il']:
            def indices(name):
                return {(r['group'],r['index']) for r in data if r[name]!=r['truth'] and
                    (category=='all' or category in r[name+'_type'].split('+'))}
            a,b=indices(source),indices(target)
            wins=len(a-b)
            losses=len(b-a)
            n=wins+losses
            p=min(1,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)
            results.append(dict(group=group,source=source,target=target,category=category,
                                before=len(a),after=len(b),resolved=wins,added=losses,net=wins-losses,paired_p=round(p,5)))
write('paired.csv',results)
