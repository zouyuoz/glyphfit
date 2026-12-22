import pilot as p
from pilot import *
import time
STEPS=[0,5,10,30,50,100,300,1000]
def sync():
    if D=='cuda': t.cuda.synchronize()
def start_net(seed):
    if seed==0:return None
    net=model()
    net.load_state_dict(t.load(f'pixel_{seed}.pt',map_location=D,weights_only=True))
    return net.eval()
def solve(net,a,y,steps=STEPS):
    sync()
    start=time.perf_counter()
    with t.no_grad():
        u=t.zeros(len(a),4,8,device=D) if net is None else net(t.cat([a,y],1)).reshape(-1,4,8)
    u.requires_grad_()
    best=t.full((len(a),),float('inf'),device=D)
    bz=t.zeros_like(u)
    result=[]
    elapsed=0
    for i in range(steps[-1]+1):
        z=1.25*u.tanh()
        pred=compose(transform(a,z))
        loss=(pred-y).square().mean((1,2,3))
        with t.no_grad():
            bz=t.where((loss<best)[:,None,None],z,bz)
            best=t.minimum(loss,best)
        if i in steps:
            sync()
            elapsed+=time.perf_counter()-start
            result.append((i,elapsed,bz,best))
            start=time.perf_counter()
        if i==0: opt=t.optim.Adam([u],lr=.055,fused=(D=='cuda'))
        if i<steps[-1]:
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
    return result
def evaluate(rows,a,y):
    with t.no_grad():
        for i,sec,z,loss in rows:
            img=compose(transform(a,z))
            m=metrics(img,y)
            assert t.isfinite(loss).all() and (m['MSE']-loss).abs().max()<1e-6
            yield [i,sec,*[v.cpu().numpy() for v in m.values()],z.cpu().numpy()]
def data():
    p.templates=bank()
    return batch(1024,generator(802))
def synthetic():
    a,b,y,z,idx=data()
    Path('runs').mkdir(exist_ok=True)
    nets={k:start_net(k) for k in (0,17,29,41)}
    solve(nets[17],a[:64],y[:64],[0,10])
    for j in range(16):
        for seed in ([0,17] if j%2==0 else [17,0]):
            out=Path(f'runs/{seed}_{j}.npz')
            if out.exists(): continue
            sl=slice(64*j,64*(j+1))
            rows=solve(nets[seed],a[sl],y[sl])
            s,sec,iou,bf,mse,par=zip(*evaluate(rows,a[sl],y[sl]))
            np.savez(out,steps=s,time=sec,iou=iou,bf=bf,mse=mse,z=par)
            print(seed,j,round(sec[-1],3),np.mean(iou[-1]),flush=True)
if __name__=='__main__':synthetic()
