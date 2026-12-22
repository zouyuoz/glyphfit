from ablate import *
def main(path):
    names,_,y=read(path)
    base=t.tensor([json.loads((Path('predictions')/n).with_suffix('.json').read_text())['z'] for n in names],device=D)
    for key in ('calibrated','affine','five','four'):
        cold=t.tensor(np.load('runs/'+key+'.npz')['z'],device=D)
        count=dict(four=4,calibrated=4,affine=6,five=5)[key]
        mask=t.zeros_like(base[:1]);mask[:,:,:count]=1
        bias=cold*(1-mask)
        scores=[]
        for word in sorted(set(n[:4] for n in names)):
            ids=[i for i,name in enumerate(names) if name[:4]==word]
            w,_=optimize(base[ids]*mask,y[ids],lambda q:render(word,q*mask+bias[ids],4),65,.005)
            w=w*mask+bias[ids]
            u=t.cat([render(word,q,8) for q in w.split(2)])
            v=metrics((u*253).round()/253,y[ids])
            scores.append((w.cpu().numpy(),v['IoU'].cpu().numpy(),v['MSE'].cpu().numpy()))
        w,iou,mse=[np.concatenate(v) for v in zip(*scores)]
        np.savez('runs/warm_'+key+'.npz',names=names,z=w,iou=iou,mse=mse)
        print(key,iou.mean(),iou.min(),(iou>=.99).sum(),flush=True)
if __name__=='__main__':main(sys.argv[1])
