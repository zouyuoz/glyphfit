from test_iou import *
from collections import OrderedDict
keys=['tx','ty','rotation','scale','aspect','shear','px','py']
experiments=OrderedDict([('five',[5,6,7]),('four',[4,5,6,7]),('affine',[6,7]),('control',[])]+[('no_'+k,[i]) for i,k in enumerate(keys)])
def evaluate(path):
    names,ims,y=read(path)
    base=t.tensor([json.loads((Path('predictions')/n).with_suffix('.json').read_text())['z'] for n in names],device=D)
    idx=t.tensor([[letters.index(c) for c in n[:4]] for n in names],device=D)
    a=bank()[idx,t.arange(4,device=D)]
    def center(x):
        def mid(v):return (v.float().argmax(1)+v.shape[1]-1-v.flip(1).float().argmax(1))/2
        m=x[:,0]>.5
        return t.stack([mid(m.any(1)),mid(m.any(2))],1)
    startz=t.zeros_like(base);startz[:,:,:2]=(center(y)-center(compose(a)))[:,None]/5
    Path('runs').mkdir(exist_ok=True)
    for key,drop in experiments.items():
        path=Path('runs')/(key+'.npz')
        if path.exists():continue
        start=time.perf_counter()
        mask=t.ones_like(base[:1]);mask[:,:,drop]=0
        cold=key in ('four','five','affine')
        big=any(k<4 for k in drop)
        fn=lambda q:compose(transform(a,q*mask))
        z=base*mask
        if cold or big:
            init=startz*mask if cold else z
            q,_=optimize(init,y,fn,120,.075,True)
            q,_=optimize(q,y,fn,160,.035)
            if cold:z=q
            else:
                qloss=(fn(q)-y).square().mean((1,2,3))
                zloss=(fn(z)-y).square().mean((1,2,3))
                z=t.where((qloss<zloss)[:,None,None],q,z)
        values=[]
        for word in sorted(set(n[:4] for n in names)):
            ix=[i for i,n in enumerate(names) if n[:4]==word]
            w,_=optimize(z[ix],y[ix],lambda q:render(word,q*mask,4),100 if cold or big else 65,.015 if cold or big else .003)
            assert (w*(1-mask)).abs().max()==0
            u=t.cat([render(word,q,8) for q in w.split(2)])
            u=(u*253).round()/253
            v=metrics(u,y[ix])
            values.append((w.cpu().numpy(),v['IoU'].cpu().numpy(),v['MSE'].cpu().numpy()))
            if cold:
                out=Path(key)/word;out.mkdir(exist_ok=True,parents=True)
                for k,i in enumerate(ix):rgb(u[k]).save(out/Path(names[i]).name)
        w,iou,mse=[np.concatenate(v) for v in zip(*values)]
        np.savez(path,z=w,iou=iou,mse=mse,names=names)
        print(key,round(time.perf_counter()-start,1),iou.mean(),iou.min(),(iou>=.99).sum(),mse.mean(),flush=True)
if __name__=='__main__':evaluate(sys.argv[1])
