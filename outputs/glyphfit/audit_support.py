import json,csv
from generate import font_sizes,ROOT
from collections import Counter
out=ROOT.parents[1]/'reports/f-audit'
allrows={int(r['index']):float(r['overlap']) for r in csv.DictReader((out/'training_detail.csv').open()) if r['source']=='normal' and int(r['step'])>120000 and r['type']=='error'}
rows=[]
for row in map(json.loads,(ROOT/'models/hard/query40_b64_180k/hard_examples.jsonl').open()):
 if row['sample_index'] not in allrows:continue
 ov=allrows[row['sample_index']]
 d=row['clockwise_deg'];s=row['size_pt'];w=row['truth'];q=font_sizes(w)
 tilt=any(6<=a and b<=-5 for a,b in zip(d,d[1:]))
 angle=max(abs(a-b) for a,b in zip(d,d[1:]))>=18
 size=max(s)-min(s)>=9 and max(s)==max(q) and min(s)==min(q)
 other=not set(w)&set('il') and any(c in 'nahdfjt' for c in w[1:3])
 flags=dict(overlap=tilt and ov>=.3, il_j=tilt and ov>=.4 and 'j' in w and bool(set(w[1:3])&set('il')),angle=angle,size=size,other=tilt and ov>=.2 and other)
 rows.append(dict(index=row['sample_index'],truth=w,prediction=row['prediction'],max_overlap=ov,covered=any(flags.values()),**flags))
assert len(rows)==132
with (out/'support.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(Counter(r['covered'] for r in rows),Counter(r['covered'] for r in rows if 'mm' in r['truth']))
print({k:sum(r[k] for r in rows) for k in flags})
