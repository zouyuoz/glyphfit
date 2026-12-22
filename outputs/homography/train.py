from geometry import *
import argparse, time, json, csv
from pathlib import Path
from torch import nn

device='cuda' if t.cuda.is_available() else 'cpu'
def rng(seed): return t.Generator(device=device).manual_seed(seed)

def net():
    layers=[nn.AvgPool2d(2)]
    for a,b in [(2,16),(16,32),(32,48),(48,64)]:
        layers.extend([nn.Conv2d(a,b,3,2,1,bias=False),nn.BatchNorm2d(b),nn.ReLU()])
    model=nn.Sequential(*layers,nn.Flatten(),nn.Linear(1024,128),nn.ReLU(),nn.Linear(128,8))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model.to(device)

def lossfn(m,l,z,x,h,sigma):
    if l in ['mse','std']:
        err=z-labels(h)[m]
        return (err/sigma if l=='std' else err).square().mean()
    pred=decode(m,z)
    pts=C.to(h) if l=='corner' else grid(9,h)
    geom=(project(pred,pts)-project(h,pts)).square().sum(-1).mean()
    if l in ['grid','corner']: return geom
    diff=warp(x[:,:1],pred)-x[:,1:]
    if l=='pixel': return diff.square().mean()
    multi=t.stack([F.avg_pool2d(diff,k).square().mean() for k in [1,2,4,8,16]]).mean()
    return multi if l=='multi' else geom+multi

@t.no_grad()
def metrics(pred,h,x):
    valid=(t.isfinite(pred).all((1,2)) & (pred[:,2,:2].abs().sum(1)<.999) & (t.linalg.det(pred)>1e-6))
    def error(pts): return (project(pred,pts)-project(h,pts)).norm(dim=-1).mean(1)*63.5
    g=error(grid(9,h))
    c=error(C.to(h))
    pix=(warp(x[:,:1],pred)-x[:,1:]).square().mean((1,2,3))
    return dict(grid=g[valid].mean().item(),corner=c[valid].mean().item(),median=g[valid].quantile(.5).item(),
                p95=g[valid].quantile(.95).item(),pixel=pix[valid].mean().item(),invalid=(~valid).float().mean().item()),g

def run(args):
    bank=glyphs().to(device)
    trainbank=bank[:20] if args.holdout else bank
    val=sample(bank,520,rng(8101),ordered=True)
    test=sample(bank,1300,rng(8102),ordered=True)
    sigmas=labels(geo((t.rand(32768,8,device=device,generator=rng(8103))*2-1)*bank.new_tensor(limits)))
    root=Path(args.out)
    root.mkdir(exist_ok=True,parents=True)
    config={k:v for k,v in vars(args).items() if k not in ("target_only","holdout") or v}
    file=root/'config.json'
    if file.exists(): assert json.loads(file.read_text())==config,'Use a new output directory for new settings'
    file.write_text(json.dumps(config,indent=2))
    for seed in args.seeds:
      for l in args.losses:
       for m in args.methods:
        path=root/f'{m}_{l}_{seed}'
        path.mkdir(exist_ok=True)
        if (path/'test.json').exists(): continue
        t.manual_seed(seed)
        model=net()
        opt=t.optim.AdamW(model.parameters(),lr=args.lr)
        gen=rng(9000+seed)
        sigma=sigmas[m].std(0)
        fixed=sample(bank,16,rng(101)) if args.overfit else None
        hist=[]
        ck=path/'model.pt'
        if ck.exists():
            state=t.load(ck,map_location=device,weights_only=True)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            gen.set_state(state['rng'].cpu())
            hist=state['hist']
        start=time.perf_counter()
        elapsed=hist[-1]['seconds'] if hist else 0
        for step in range(hist[-1]['step']+1 if hist else 0,args.steps+1):
            if step:
                model.train()
                x,h,_,_=fixed or sample(trainbank,args.batch,gen)
                model_input=x.clone() if args.target_only else x
                if args.target_only: model_input[:,0]=0
                opt.zero_grad(set_to_none=True)
                loss=lossfn(m,l,model(model_input),x,h,sigma)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                opt.step()
            if step%args.interval==0 or step==args.steps:
                model.eval()
                with t.no_grad():
                    x,h,_,_=fixed or val
                    model_input=x.clone() if args.target_only else x
                    if args.target_only: model_input[:,0]=0
                    z=model(model_input)
                    res,_=metrics(decode(m,z),h,x)
                    v=lossfn(m,l,z,x,h,sigma).item()
                    assert math.isfinite(v) and res['invalid']==0,res
                    hist.append(dict(step=step,train=loss.item() if step else None,val=v,**res,seconds=elapsed+time.perf_counter()-start))
                with open(path/'history.csv','w') as f:
                    w=csv.DictWriter(f,fieldnames=hist[0])
                    w.writeheader()
                    w.writerows(hist)
                t.save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),hist=hist),path/'temp.pt')
                (path/'temp.pt').replace(ck)
        with t.no_grad():
            model.eval()
            x,h,idx,_=fixed or test
            model_input=x.clone() if args.target_only else x
            if args.target_only: model_input[:,0]=0
            pred=decode(m,model(model_input))
            res,g=metrics(pred,h,x)
            res.update(params=sum(p.numel() for p in model.parameters()),seconds=hist[-1]['seconds'],
                       first_below_6=next((r['step'] for r in hist if r['grid']<6),None))
            np.savez(path/'pred.npz',pred=pred.cpu().numpy(),gt=h.cpu().numpy(),idx=idx.cpu().numpy(),error=g.cpu().numpy())
            (path/'test.json').write_text(json.dumps(res,indent=2))
            print(path,round(res['grid'],3),round(res['corner'],3),round(res['seconds'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='phase1')
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--interval',type=int,default=50)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--methods',choices=names,nargs='+',default=names)
    p.add_argument('--losses',choices=['grid','mse','std','corner','pixel','multi','hybrid'],nargs='+',default=['grid','mse','std'])
    p.add_argument('--overfit',action='store_true')
    p.add_argument("--target-only",action="store_true")
    p.add_argument("--holdout",action="store_true")
    run(p.parse_args())
