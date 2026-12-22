from train import *
import string
from collections import defaultdict

@t.no_grad()
def main():
    cases={}
    lower=glyphs().to(device)
    for key,bank,factor in [('lower',lower,1),('upper',glyphs(string.ascii_uppercase),1),
                            ('digits',glyphs(string.digits),1),('larger',lower,1.5),
                            ('other_font',glyphs(font='DejaVuSans.ttf'),1)]:
        cases[key]=sample(bank.to(device),1300,rng(8102),factor,ordered=True)[:2]
    x,h=cases['lower']
    cases['uz']=(x[t.arange(1300)%26>=20],h[t.arange(1300)%26>=20])
    offset=t.rand(1300,8,device=device,generator=rng(8800))*.8-.4
    H=decode('Corners',offset)
    assert (t.linalg.det(H)>0).all() and (H[:,2,:2].abs().sum(1)<1).all()
    cases['corner_sample']=(t.cat([x[:,:1],warp(x[:,:1],H)],1),H)
    rows=[]
    model=net().eval()
    for folder in ['phase1','holdout','target']:
        for path in sorted(Path(folder).glob('*/model.pt')):
            m,l,seed=path.parent.name.split('_')
            model.load_state_dict(t.load(path,map_location=device,weights_only=True)['model'])
            for key,(x,h) in cases.items():
                model_input=x
                if folder=="target":
                    model_input=x.clone()
                    model_input[:,0]=0
                pred=decode(m,model(model_input))
                res,_=metrics(pred,h,x)
                rows.append(dict(folder=folder,method=m,loss=l,seed=seed,case=key,**res))
    with open('generalization.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    groups=defaultdict(list)
    for r in rows: groups[r['folder'],r['method'],r['loss'],r['case']].append(r['grid'])
    with open('transfer.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['folder','method','loss']+list(cases))
        for a,b,c in sorted(set(k[:3] for k in groups)):
            w.writerow([a,b,c]+[round(np.mean(groups[a,b,c,key]),4) for key in cases])
if __name__=='__main__': main()
