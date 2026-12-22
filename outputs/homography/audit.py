from train import *
from collections import defaultdict
base=None
rows=[]
groups=defaultdict(list)
for folder,total in [('phase1',36),('phase2',12),('target',3),('holdout',3),('pilot',12)]:
    files=sorted(Path(folder).glob('*/test.json'))
    assert len(files)==total
    for f in files:
        d=np.load(f.parent/'pred.npz')
        if base is None: base=d['gt']
        assert np.array_equal(base,d['gt']) and np.array_equal(d['idx'],np.arange(1300)%26)
        data=json.loads(f.read_text())
        assert data['invalid']==0 and np.isfinite(d['error']).all()
        assert abs(d['error'].mean()-data['grid'])<1e-5
        m,l,seed=f.parent.name.split('_')
        groups[folder,m,l].append(d['error'].reshape(50,26).mean(0))
print('Verified matching test transforms and letter order, all 66 runs valid')
with open('letters.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['folder','method','loss',*'abcdefghijklmnopqrstuvwxyz'])
    for key,vals in groups.items():
        w.writerow([*key,*np.mean(vals,0).round(4)])
v=np.mean([s for k,s in groups.items() if k[0]=='phase1'],(0,1))
print('Per-letter mean over 36 runs',sorted(zip('abcdefghijklmnopqrstuvwxyz',v.round(3).tolist()),key=lambda x:x[1]))
