"""Eight independent scalars per image. No fitted positions or lookup tables."""
import argparse,time
from run import discover,save,measure,Image,csv,json,datetime
from renderer import ROOT,D,outline,glyphs,font,mixed_render,t,np,F,Path,lru_cache

@lru_cache(None)
def metrics(c):
    em=font['head'].unitsPerEm
    x0,y0,x1,y1=outline(c)[1]
    return (y0/em,glyphs[font.getBestCmap()[ord(c)]].width/em,(x0+x1)/(2*em),
            30*em/(y1-y0) if c in 'onx' else 50.)

def layout(words):
    data=t.tensor([[metrics(c) for c in w] for w in words],device=D)
    return (*data.unbind(-1),data.new_tensor([28,49,70,91]))

def decode(q,meta,rounded,origins=None):
    bottom,advance,offset,base,pivot=meta
    deg,size=q.unbind(-1)
    a=t.deg2rad(deg)
    step=(advance*a.cos()+bottom*a.sin())*size-2.5 if ROTATED else advance*size-2.6
    if rounded:
        step=step+(step.round()-step).detach()
    x=10+F.pad(step[:,:3].cumsum(1),(1,0)) if origins is None else origins
    k=size/base
    tx=x-.5-pivot+size*offset*a.cos()+14.5*k*a.sin()
    ty=18+size*offset*a.sin()-14.5*k*a.cos()
    return t.stack((tx/5,ty/5,a/.26,k.log()/.12),-1),x

def solve(words,y):
    meta=layout(words)
    s=(96/meta[1].sum(1,keepdim=True)).expand(-1,4)
    q=t.stack([t.zeros_like(s),s],-1)
    for n,steps,lr,rounded in [(1,90,.85,False),(1,65,.25,True),(2,40,.08,True)]:
        p=q.clone().requires_grad_()
        opt=t.optim.Adam([p],lr=lr)
        sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        best=t.full_like(s[:,0],float('inf'))
        for i in range(steps):
            z,_=decode(p,meta,rounded)
            e=mixed_render(words,z,n)-y
            loss=e.square().mean((1,2,3))
            if not rounded:
                loss=loss*.15+sum(F.avg_pool2d(e,k,2,k//2).square().mean((1,2,3)) for k in (5,11,19))
            with t.no_grad():
                q=t.where((loss<best)[:,None,None],p,q)
                best=t.minimum(loss,best)
            opt.zero_grad();loss.sum().backward();opt.step();sched.step()
            with t.no_grad():
                p[:,:,0].clamp_(-10,10);p[:,:,1].clamp_(30,75)
    return q

ROTATED=True

def main():
    global ROTATED
    cli=argparse.ArgumentParser()
    cli.add_argument('--input',type=Path,default=ROOT/'targets')
    cli.add_argument('--batch',type=int,default=128)
    cli.add_argument('--out',type=Path,default=ROOT/'rule8_results'/datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    cli.add_argument('--simple',action='store_true',help='use unrotated advance minus 2.6')
    args=cli.parse_args()
    ROTATED=not args.simple
    paths=[p for _,files in discover(args.input) for p in files]
    args.out.mkdir(parents=True,exist_ok=False)
    print(args.out,D,len(paths))
    tick=time.perf_counter()
    rows=[]
    for start in range(0,len(paths),args.batch):
        part=paths[start:start+args.batch]
        words=tuple(p.parent.name for p in part)
        reds=np.stack([np.asarray(Image.open(p).convert('RGB'))[:,:,0] for p in part])
        y=((t.tensor(reds,device=D).float()-2)/253).clamp(0,1)[:,None]
        q=solve(words,y)
        for label,v in [('continuous',q),('integer',q.round())]:
            z,x=decode(v,layout(words),True)
            pred=t.cat([mixed_render(words[i:i+8],z[i:i+8],8) for i in range(0,len(part),8)])
            rgb=np.rint(np.array([2,109,223])+pred[:,0].cpu().numpy()[...,None]*np.array([253,146,32])).astype(np.uint8)
            for p,r,img,values,xs in zip(part,reds,rgb,v.tolist(),x.tolist()):
                dst=args.out/label/p.parent.name/p.name
                dst.parent.mkdir(exist_ok=True,parents=True)
                Image.fromarray(img).save(dst)
                score,mse=measure(r,img[:,:,0])
                dst.with_suffix('.json').write_text(json.dumps(dict(word=p.parent.name,IoU=score,fields=['angle_deg','em_px'],values=values,derived_x=xs,baseline=68),indent=2))
                rows.append(dict(word=p.parent.name,file=p.name,mode=label,IoU=score,MSE=mse))
        print(start+len(part),np.mean([r['IoU'] for r in rows if r['mode']=='continuous']),round(time.perf_counter()-tick,1))
    save(args.out/'scores.csv',rows)
    save(args.out/'summary.csv',[dict(mode=label,n=len(u),mean=u.mean(),median=np.median(u),p05=np.percentile(u,5),minimum=u.min(),ge99=int((u>=.99).sum())) for label in ('continuous','integer') for u in [np.array([r['IoU'] for r in rows if r['mode']==label])]])
if __name__=='__main__':main()
