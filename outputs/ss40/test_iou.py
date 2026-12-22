from pilot import *
from geometry import adj,rgb
import io,zipfile,re,time
from functools import lru_cache
from PIL import ImageFont

def read(path):
    with zipfile.ZipFile(path) as zipf:
        names=[n for n in zipf.namelist() if re.fullmatch('[a-z]{4}/[^/]+[.]png',n)]
        names.sort(key=lambda n:(n.split('/')[0],int(re.search(r'\d+',n).group())))
        im=[Image.open(io.BytesIO(zipf.read(n))).convert('RGB') for n in names]
    assert all(i.size==(120,100) for i in im)
    a=np.stack([np.asarray(i)[:,:,0] for i in im]).astype(np.float32)
    return names,im,t.tensor(((a-2)/253).clip(0,1),device=D)[:,None]
@lru_cache(None)
def high(word):
    font=ImageFont.truetype('assets/SpicyRice-Regular.ttf',400)
    tex=[];fac=[]
    for c,x in zip(word,centers):
        canvas=Image.new('L',(900,900))
        ImageDraw.Draw(canvas).text((300,500),c,font=font,fill=255,anchor='ls')
        box=canvas.getbbox()
        im=canvas.crop(box)
        w=round(im.width/8);h=30 if c in 'onx' else round(im.height/8)
        left=x-w//2;top=64+round((box[1]-500)/8)
        assert max(im.size)<=512
        pad=Image.new('L',(512,512));pad.paste(im,(0,0))
        tex.append(np.asarray(pad))
        fac.append([left-.5,top-.5,2*im.width/(512*w),2*im.height/(512*h)])
    return t.tensor(np.stack(tex),device=D)[:,None].float()/255,t.tensor(fac,device=D)[:,None,None]
M=t.tensor([[59.5,0,59.5],[0,49.5,49.5],[0,0,1]],device=D)
Mi=t.linalg.inv(M)
def hp(z):return M@matrices(z,z)@Mi
@lru_cache(None)
def points(n):
    x,y=t.meshgrid((t.arange(120*n,device=D)+.5)/n-.5,(t.arange(100*n,device=D)+.5)/n-.5,indexing='xy')
    return t.stack([x,y,t.ones_like(x)],-1).reshape(-1,3)
def render(word,z,n):
    tex,fac=high(word)
    inv=adj(hp(z).reshape(-1,3,3))
    g=(points(n)@inv.transpose(1,2)).reshape(len(z),4,100*n,120*n,3)
    coords=(g[...,:2]/g[...,2:]-fac[...,:2])*fac[...,2:]-1
    grid=coords.transpose(0,1).reshape(4,-1,120*n,2)
    warped=F.grid_sample(tex,grid,align_corners=False).reshape(4,len(z),100*n,120*n).transpose(0,1)
    return F.avg_pool2d(compose(warped),n)
def optimize(z,y,fn,steps,lr,coarse=False):
    par=z.detach().clone().requires_grad_()
    cap=z.new_tensor([4.,4.,2.,2.,2.,2.,2.,2.])
    opt=t.optim.Adam([par],lr=lr)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    best=t.full((len(y),),float('inf'),device=D);bestz=par.detach().clone()
    for step in range(steps+1):
        e=fn(par)-y
        loss=e.square().mean((1,2,3))
        if coarse:
            loss=loss*.1+sum(F.avg_pool2d(e,k,2,k//2).square().mean((1,2,3)) for k in (5,11,19))
        with t.no_grad():
            bestz=t.where((loss<best)[:,None,None],par,bestz)
            best=t.minimum(best,loss)
        if step<steps:
            opt.zero_grad(set_to_none=True);loss.sum().backward();opt.step();sched.step()
            with t.no_grad():par.clamp_(-cap,cap)
    assert t.isfinite(best).all()
    return bestz,best
def main(path):
    names,ims,y=read(path)
    net=model();net.load_state_dict(t.load('pixel_17.pt',map_location=D,weights_only=True));net.eval()
    idx=t.tensor([[letters.index(c) for c in name[:4]] for name in names],device=D)
    a=bank()[idx,t.arange(4,device=D)]
    with t.no_grad(): cnn=1.25*net(t.cat([a,y],1)).reshape(-1,4,8).tanh()
    def bounds(x):
        mask=x[:,0]>.5
        def mid(v):
            return (v.float().argmax(1)+v.shape[1]-1-v.flip(1).float().argmax(1))/2
        return t.stack([mid(mask.any(1)),mid(mask.any(2))],1)
    aligned=t.zeros_like(cnn)
    aligned[:,:,:2]=(bounds(y)-bounds(compose(a)))[:,None]/5
    options=[]
    for init in [aligned,cnn]:
        fn=lambda p:compose(transform(a,p))
        q,_=optimize(init,y,fn,120,.075,True)
        options.append(optimize(q,y,fn,160,.035))
    use_cnn=options[1][1]<options[0][1]
    z=t.where(use_cnn[:,None,None],options[1][0],options[0][0])
    print('coarse',metrics(compose(transform(a,z)),y)['IoU'].cpu().numpy(),flush=True)
    rows=[]
    for word in sorted(set(n[:4] for n in names)):
        ix=[i for i,name in enumerate(names) if name[:4]==word]
        out=Path('predictions')/word;out.mkdir(exist_ok=True,parents=True)
        w,_=optimize(z[ix],y[ix],lambda q:render(word,q,4),220,.015)
        u=t.cat([render(word,q,8) for q in w.split(2)])
        H=hp(w);H=H/H[:,:,2:3,2:3]
        for k,i in enumerate(ix):
            pic=rgb(u[k])
            filename=Path(names[i]).name
            pic.save(out/filename)
            r=np.asarray(pic)[:,:,0];s=np.asarray(ims[i])[:,:,0]
            mask=r>128;truth=s>128
            inter=int((mask&truth).sum());union=int((mask|truth).sum())
            score=inter/union
            rows.append(dict(word=word,file=filename,IoU=score,intersection=inter,union=union,FP=int((mask&~truth).sum()),FN=int((~mask&truth).sum()),MSE=float(np.mean(((r.astype(float)-s)/253)**2)),init='CNN' if use_cnn[i] else 'Centered'))
            (out/filename).with_suffix('.json').write_text(json.dumps(dict(H_pixels=H[k].tolist(),z=w[k].tolist()),indent=2))
        print(word,[round(r['IoU'],4) for r in rows[-len(ix):]],flush=True)
        with open('scores.csv','w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main(sys.argv[1])
