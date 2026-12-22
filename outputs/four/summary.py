import csv,numpy as np
from collections import defaultdict
groups=defaultdict(list)
for name in ['scores','baseline','refined']:
    for r in csv.DictReader(open(name+'.csv')):
        k=r['model']
        if k.split('_')[-1].isdigit():k=k.rsplit('_',1)[0]
        groups[k,r['overlap']].append([float(r[c]) for c in ['IoU','BF1','MSE','IoU_P05']])
with open('summary.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['method','overlap','seeds','IoU','BF1','MSE','IoU_P05','IoU_sd'])
    for (k,group),vals in groups.items():
        assert len(vals)==(1 if k.startswith('identity') else 3)
        w.writerow([k,group,len(vals),*np.mean(vals,0).round(7),np.std(vals,0,ddof=int(len(vals)>1))[0].round(7)])
