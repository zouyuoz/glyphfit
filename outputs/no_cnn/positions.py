from ablate import *
def probe(path):
    names,ims,y=read(path)
    z=t.tensor([json.loads((Path('predictions')/n).with_suffix('.json').read_text())['z'] for n in names],device=D)
    # Rasterize each layer separately. Keep the three unaffected layers unchanged.
    def layers(word,w):
        tex,fac=high(word)
        inv=adj(hp(w).reshape(-1,3,3))
        g=(points(8)@inv.transpose(1,2)).reshape(len(w),4,800,960,3)
        uv=(g[...,:2]/g[...,2:]-fac[...,:2])*fac[...,2:]-1
        return F.grid_sample(tex,uv.transpose(0,1).reshape(4,-1,960,2),align_corners=False).reshape(4,len(w),800,960).transpose(0,1)
    def iou(u,target):
        mask=(F.avg_pool2d(u,8)*253).round()>126
        return ((mask&target).sum((1,2,3))/(mask|target).sum((1,2,3))).cpu().numpy()
    table=[]
    for s in range(0,len(names),2):
        word=names[s][:4];w=z[s:s+2];truth=y[s:s+2]>.5
        ref=layers(word,w)
        orig=iou(compose(ref),truth)
        fixed=t.stack([(1-ref[:,[i for i in range(4) if i!=j]]).prod(1) for j in range(4)],1)
        for k,key in enumerate(keys):
            off=w.clone();off[:,:,k]=0
            all_masks=1-fixed*(1-layers(word,off))
            vals=iou(all_masks.flatten(0,1)[:,None],truth.repeat_interleave(4,0)).reshape(-1,4)
            for j in range(4):
                for b in range(2):table.append([names[s+b],j+1,word[j],key,orig[b],vals[b,j],100*float(orig[b]-vals[b,j])])
    with open('positions.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['image','position','letter','parameter','base','disabled','drop_pp']);writer.writerows(table)
    with open('positions_mean.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['parameter','1','2','3','4'])
        for key in keys:writer.writerow([key]+[np.mean([r[-1] for r in table if r[1]==j and r[3]==key]) for j in range(1,5)])
if __name__=='__main__':probe(sys.argv[1])
