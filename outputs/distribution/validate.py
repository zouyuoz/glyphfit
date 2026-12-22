from analyze import *
sys.path.insert(0,str(root.parent/'glyphfit'))
from renderer import render,D
import torch as t
from PIL import Image
full=valid.reshape(-1,4).all(1)
def matrix(x,y,angle,s):
    return np.stack([x/5,y/5,angle/.26,np.log(s)/.12],1).reshape(-1,4,4)
theta=np.deg2rad(X[:,2].round())
pct=X[:,3].round()/100
em=size.round()/info[:,0]
def pivot_fit(angle=a,s=k):
    return matrix(X[:,0],X[:,1],angle,s)
def anchor_fit(angle=a,s=k):
    tx=px.round()-.5-pivot-s*(dx*np.cos(angle)-14.5*np.sin(angle))
    ty=67.5-49.5-s*(dx*np.sin(angle)+14.5*np.cos(angle))
    return matrix(tx,ty,angle,s)
variants=dict(angle=pivot_fit(theta),percent=pivot_fit(s=pct),em=pivot_fit(s=em),
              tx_ty=matrix(X[:,0].round(),X[:,1].round(),a,k),angle_percent=pivot_fit(theta,pct),
              angle_em=pivot_fit(theta,em),anchor=anchor_fit(),anchor_angle=anchor_fit(theta),
              anchor_angle_percent=anchor_fit(theta,pct),anchor_angle_em=anchor_fit(theta,em),
              all_raw=matrix(X[:,0].round(),X[:,1].round(),theta,pct))
results=[]
for i0 in range(len(full)):
    i=4*i0
    path=rows[i][0].replace('.json','.png')
    target=np.asarray(Image.open(root.parent/'glyphfit/targets'/path))[:,:,0]>128
    prev=np.asarray(Image.open(folder/path))[:,:,0]>128
    assert abs((target&prev).sum()/(target|prev).sum()-iou[i])<1e-8
    z=t.tensor(np.stack([v[i0] for v in variants.values()]),device=D,dtype=t.float32)
    out=t.cat([render(words[i],q,8) for q in z.split(3)])[:,0].cpu().numpy()>.5
    val=(out&target).sum((1,2))/(out|target).sum((1,2))
    results.append([path,int(full[i0]),iou[i],*val])
with open('validation.csv','w') as f:
    w=csv.writer(f);w.writerow(['image','reliable','fit',*variants.keys()]);w.writerows(results)
with open('rounding.csv','w') as f:
    w=csv.writer(f);w.writerow(['subset','method','mean_IoU_pct','gain_pp','better','tie','worse','min_pct'])
    for label,m in [('all',np.ones(len(full),bool)),('reliable',full),('other',~full),('with_x',full&np.array(['x' in s for s in words[::4]]))]:
        v=np.array([r[2:] for r in results])[m]
        for j,name in enumerate(['fit',*variants]):
            delta_iou=v[:,j]-v[:,0]
            w.writerow([label,name,100*v[:,j].mean(),100*delta_iou.mean(),sum(delta_iou>1e-10),sum(abs(delta_iou)<=1e-10),sum(delta_iou< -1e-10),100*v[:,j].min()])
    for label,m in [('any_scale_bound',cap.reshape(-1,4).any(1)),('no_scale_bound',~cap.reshape(-1,4).any(1))]:
        v=np.array([r[2:] for r in results])[m]
        for j,name in enumerate(['fit',*variants]):
            delta_iou=v[:,j]-v[:,0]
            w.writerow([label,name,100*v[:,j].mean(),100*delta_iou.mean(),sum(delta_iou>1e-10),sum(abs(delta_iou)<=1e-10),sum(delta_iou< -1e-10),100*v[:,j].min()])
