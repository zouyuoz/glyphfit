import pilot as p
from pilot import *
import time
p.templates=bank()
a,b,y,z,idx=batch(64,generator(802))
assert a.shape==(64,4,100,120)
for c in 'onx':
    assert int((p.templates[letters.index(c),1]>.5).any(1).sum())==30
assert (transform(a,z*0)-a).abs().max()<3e-5
u=z.clone().requires_grad_()
transform(a,u).square().mean().backward()
assert t.isfinite(u.grad).all()
print('checks passed',D)
for seed in (17,29,41):
    if Path(f'pixel_{seed}.pt').exists():continue
    if D=='cuda':t.cuda.synchronize()
    start=time.perf_counter()
    net=train('pixel',seed,800)
    if D=='cuda':t.cuda.synchronize()
    seconds=time.perf_counter()-start
    print(seed,seconds,flush=True)
    with open('training.csv','a') as f:print(seed,seconds,sep=',',file=f)
