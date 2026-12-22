"""CNN-free 5-parameter reconstruction of a known four-letter word."""
from test_iou import *
def fit5(word,images):
    if len(word)!=4 or not all(ch in letters for ch in word):raise ValueError('Expected four lowercase letters')
    if not all(im.size==(120,100) for im in images):raise ValueError('Expected 120 x 100')
    y=t.tensor(np.stack([np.asarray(im.convert('RGB'))[:,:,0] for im in images]),device=D).float()
    y=((y-2)/253).clamp(0,1)[:,None]
    a=bank()[[letters.index(c) for c in word],t.arange(4,device=D)][None].expand(len(images),-1,-1,-1)
    def center(x):
        def mid(v):return (v.float().argmax(1)+v.shape[1]-1-v.flip(1).float().argmax(1))/2
        m=x[:,0]>.5
        return t.stack([mid(m.any(1)),mid(m.any(2))],1)
    w=a.new_zeros(len(y),4,5)
    w[:,:,:2]=(center(y)-center(compose(a)))[:,None]/5
    pad=lambda v:F.pad(v,(0,3))
    fn=lambda v:compose(transform(a,pad(v)))
    w,_=optimize(w,y,fn,120,.075,True)
    w,_=optimize(w,y,fn,160,.035)
    w,_=optimize(w,y,lambda q:render(word,pad(q),4),100,.015)
    z=pad(w)
    imgs=t.cat([render(word,q,8) for q in z.split(2)])
    H=hp(z); H=H/H[:,:,2:3,2:3]
    physical=w*w.new_tensor([5.,5.,.26,.12,.08])
    return imgs,physical,H,metrics((imgs*253).round()/253,y)['IoU']
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('word')
    cli.add_argument('image')
    cli.add_argument('--out',default='single')
    args=cli.parse_args()
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    img,v,H,iou=fit5(args.word,[Image.open(args.image)])
    rgb(img[0]).save(out/'prediction.png')
    data=dict(word=args.word,IoU=iou.item(),columns=['tx_px','ty_px','rotation_rad','log_scale','half_log_aspect'],values=v[0].tolist(),H_pixels=H[0].tolist())
    (out/'result.json').write_text(json.dumps(data,indent=2))
    print('IoU',iou.item())
