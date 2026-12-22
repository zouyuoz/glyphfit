from test_iou import *
def main(path):
    names,ims,y=read(path)
    ix=t.tensor([[letters.index(c) for c in name[:4]] for name in names],device=D)
    a=bank()[ix,t.arange(4,device=D)]
    base=t.tensor([json.loads((Path('predictions')/n).with_suffix('.json').read_text())['z'] for n in names],device=D)
    # Each image's fixed aspect comes only from other images.
    aspect=t.zeros_like(base)
    chart=[]
    for c in sorted(set(''.join(n[:4] for n in names))):
        match=ix==letters.index(c)
        all_r=base[match][:,4]*.08
        chart.append([c,len(all_r),float(all_r.mean()),float(all_r.std()),float((2*all_r.mean()).exp())])
        for i,j in t.nonzero(match).tolist():
            keep=match.clone();keep[i]=False
            aspect[i,j,4]=base[keep][:,4].mean()
    with open('glyphs.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['letter','observations','mean_r','sd_r','ratio_multiplier']);writer.writerows(chart)
    def mid(x):
        def get(v):return (v.float().argmax(1)+v.shape[1]-1-v.flip(1).float().argmax(1))/2
        m=x[:,0]>.5
        return t.stack([get(m.any(1)),get(m.any(2))],1)
    mask=base.new_tensor([1,1,1,1,0,0,0,0])
    z=t.zeros_like(base);z[:,:,:2]=(mid(y)-mid(compose(a)))[:,None]/5
    fn=lambda p:compose(transform(a,p*mask+aspect))
    z,_=optimize(z,y,fn,120,.075,True)
    z,_=optimize(z,y,fn,160,.035)
    out=[]
    for word in sorted(set(n[:4] for n in names)):
        ids=[i for i,n in enumerate(names) if n[:4]==word]
        w,_=optimize(z[ids],y[ids],lambda q:render(word,q*mask+aspect[ids],4),100,.015)
        w=w*mask+aspect[ids]
        u=t.cat([render(word,q,8) for q in w.split(2)])
        u=(u*253).round()/253
        v=metrics(u,y[ids])
        out.append((w.cpu().numpy(),v['IoU'].cpu().numpy(),v['MSE'].cpu().numpy()))
        folder=Path('calibrated')/word;folder.mkdir(exist_ok=True,parents=True)
        for k,i in enumerate(ids):rgb(u[k]).save(folder/Path(names[i]).name)
    w,iou,mse=[np.concatenate(v) for v in zip(*out)]
    np.savez('runs/calibrated.npz',z=w,iou=iou,mse=mse,names=names)
    print('calibrated',iou.mean(),iou.min(),(iou>=.99).sum(),mse.mean())
if __name__=='__main__':main(sys.argv[1])
