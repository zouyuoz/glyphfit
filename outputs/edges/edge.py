from pathlib import Path
import os,sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch as t
from torch.nn import functional as F
root=Path(__file__).resolve().parent
os.chdir(root/'../curve120')
sys.path.insert(0,os.getcwd())
from pilot import bank,compose,transform,letters,centers
from geometry import rgb
def load(path):
    return ((np.asarray(Image.open(path).convert('RGB'))[:,:,0].astype(float)-2)/253).clip(0,1)
target=load('baxo.png')
info=json.load(open('real/17_1000.json'))
h=t.tensor(info['H_pixels'],dtype=t.double)
font=ImageFont.truetype('assets/SpicyRice-Regular.ttf',400)
def render(scale,H):
    # Invert target pixel subcentres into each original Pillow glyph's ink rectangle.
    def coords(n):return (t.arange(n*scale,dtype=t.double)+.5)/scale-.5
    X,Y=t.meshgrid(coords(120),coords(100),indexing='xy')
    pts=t.stack([X,Y,t.ones_like(X)],-1)
    layers=[]
    for ch,x,inv in zip('baxo',centers,t.linalg.inv(H)):
        im=Image.new('L',(900,900))
        ImageDraw.Draw(im).text((300,500),ch,font=font,fill=255,anchor='ls')
        box=im.getbbox()
        im=im.crop(box)
        w=round(im.width/8)
        height=30 if ch in 'onx' else round(im.height/8)
        left,top=x-w//2,64+round((box[1]-500)/8)
        g=pts@inv.T
        uv=g[...,:2]/g[...,2:]
        grid=2*(uv-t.tensor([left-.5,top-.5]))/t.tensor([w,height])-1
        a=F.grid_sample(t.tensor(np.array(im),dtype=t.double)[None,None]/255,grid[None],align_corners=False)[0,0]
        layers.append(a)
    return F.avg_pool2d(compose(t.stack(layers)[None]),scale)[0,0].numpy()
def widths(a):
    # Linear interpolation between adjacent pixel centres on monotone crossings.
    out=[]
    for arr in (a,a.T):
        for line in arr:
            for v in (line,line[::-1]):
                for k in np.flatnonzero((v[:-1]<.5)&(v[1:]>=.5)):
                    l=r=k
                    while l>0 and v[l]>.1 and v[l-1]<=v[l]:l-=1
                    while r+2<len(v) and v[r+1]<.9 and v[r+2]>=v[r+1]:r+=1
                    if v[l]<=.1 and v[r+1]>=.9:
                        out.append(r+(.9-v[r])/(v[r+1]-v[r])-l-(.1-v[l])/(v[l+1]-v[l]))
    return np.array(out)
def stats(a):
    w=widths(a)
    return [int(((a>.1)&(a<.9)).sum()),len(w),np.median(w),((a-target)**2).mean(),((a>.5)&(target>.5)).sum()/((a>.5)|(target>.5)).sum()]
src=bank()[[letters.index(c) for c in 'baxo'],t.arange(4)][None]
z=t.tensor(info['z'],device=src.device)[None]
def toalpha(x):return np.rint(x[0,0].cpu().numpy()*253)/253
imgs={'Target':target,'Pillow source':toalpha(compose(src)),'Current':toalpha(compose(transform(src,z))),'8x area':np.rint(render(8,h)*253)/253}
assert np.allclose(load('real/17_1000.png'),imgs['Current'],atol=1/253+.000001)
for name,a in imgs.items(): print(name,stats(a))
rgb(t.tensor(imgs['8x area'])).save(root/'supersampled.png')
from pilot import matrices
dev=src.device
M=src.new_tensor([[59.5,0,59.5],[0,49.5,49.5],[0,0,1]])
Mi=t.linalg.inv(M)
def pix(z):return M@matrices(src,z)[0]@Mi
# Supersample original ink rectangles with a padded texture atlas.
textures=[]; factors=[]
for ch,x in zip('baxo',centers):
    im=Image.new('L',(900,900))
    ImageDraw.Draw(im).text((300,500),ch,font=font,fill=255,anchor='ls')
    box=im.getbbox();im=im.crop(box)
    w=round(im.width/8);height=30 if ch in 'onx' else round(im.height/8)
    left,top=x-w//2,64+round((box[1]-500)/8)
    tex=Image.new('L',(400,400));tex.paste(im,(0,0))
    textures.append(np.array(tex))
    factors.append([left-.5,top-.5,2*im.width/(400*w),2*im.height/(400*height)])
tex=t.tensor(np.stack(textures),device=dev)[:,None].float()/255
fac=src.new_tensor(factors)[:,None,None]
N=4
u,v=t.meshgrid((t.arange(120*N,device=dev)+.5)/N-.5,(t.arange(100*N,device=dev)+.5)/N-.5,indexing='xy')
points=t.stack([u,v,t.ones_like(v)],-1).reshape(-1,3)
from geometry import adj
def ss(z):
    g=(points@adj(pix(z)).transpose(1,2)).reshape(4,100*N,120*N,3)
    coords=(g[...,:2]/g[...,2:]-fac[...,:2])*fac[...,2:]-1
    return F.avg_pool2d(compose(F.grid_sample(tex,coords,align_corners=False)[:,0][None]),N)
y=src.new_tensor(target)[None,None]
for label,fn in [('bilinear',lambda w:compose(transform(src,w))),('supersample',ss)]:
    for limit in [1.25,2.0,"b_x"]:
        cap=t.full_like(z,1.25 if limit=="b_x" else limit)
        if limit=="b_x":cap[0,0,0]=2.
        par=z.clone().requires_grad_()
        opt=t.optim.Adam([par],lr=.015)
        sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,220,eta_min=.00005)
        best=1.
        for step in range(221):
            opt.zero_grad()
            loss=(fn(par)-y).square().mean()
            if loss.item()<best:best=loss.item();bestz=par.detach().clone()
            loss.backward();opt.step();sched.step()
            with t.no_grad():par.clamp_(-cap,cap)
        a=toalpha(fn(bestz)) if label=='bilinear' else np.rint(render(8,pix(bestz).detach().cpu().double())*253)/253
        name=f'{label}_{limit}'
        imgs[name]=a
        rgb(t.tensor(a)).save(root/(name+'.png'))
        print(name,stats(a),bestz[0,0].cpu().tolist(),flush=True)
        (root/(name+'.json')).write_text(json.dumps(dict(z=bestz[0].tolist(),H_pixels=pix(bestz).tolist()),indent=2))
import csv
with open(root/'scores.csv','w') as f:
    writer=csv.writer(f);writer.writerow(['method','transition_pixels','crossings','median_width_px','MSE','IoU'])
    for name,a in imgs.items(): writer.writerow([name,*stats(a)])
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,2,figsize=(10,6.8),dpi=160,gridspec_kw={'width_ratios':[2.45,1]})
for j,(name,label) in enumerate([('Target','Target'),('Current','Previous reconstruction'),('supersample_b_x','Supersampling + wider b translation')]):
    a=imgs[name]
    for ax,(x1,x2,y1,y2) in zip(axes[j],[(0,110,26,77),(74,106,36,74)]):
        ax.imshow(np.asarray(rgb(t.tensor(a)))[y1:y2,x1:x2],interpolation='nearest')
        ax.axis('off')
    axes[j,0].set_title(label,loc='left',fontsize=11)
    axes[j,1].set_title('o  /  nearest-neighbor zoom',fontsize=9)
fig.tight_layout(pad=.8)
fig.savefig(root/'comparison.png',bbox_inches='tight')
