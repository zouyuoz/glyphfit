"""Continuous glyph layout and inverse sampling, without integer-sized glyph boxes."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch as t
import torch.nn.functional as F
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from matplotlib.path import Path as Outline
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.transforms import Affine2D

ROOT=Path(__file__).resolve().parent
D='cuda' if t.cuda.is_available() else 'cpu'
font=TTFont(ROOT/'assets/SpicyRice-Regular.ttf')
glyphs=font.getGlyphSet()
class Pen(BasePen):
    def __init__(self):
        super().__init__(glyphs)
        self.vertices=[]
        self.codes=[]
    def add(self,p,code):
        self.vertices.append(p)
        self.codes.append(code)
    def _moveTo(self,p):self.add(p,Outline.MOVETO)
    def _lineTo(self,p):self.add(p,Outline.LINETO)
    def _qCurveToOne(self,a,b):
        for p in (a,b):self.add(p,Outline.CURVE3)
    def _curveToOne(self,a,b,c):
        for p in (a,b,c):self.add(p,Outline.CURVE4)
    def _closePath(self):self.add((0.,0.),Outline.CLOSEPOLY)

@lru_cache(None)
def outline(c):
    glyph=glyphs[font.getBestCmap()[ord(c)]]
    pen=Pen()
    glyph.draw(pen)
    bounds=BoundsPen(glyphs)
    glyph.draw(bounds)
    return Outline(pen.vertices,pen.codes),bounds.bounds

ROUNDED_CONTROL=False
SIZE=768
RATE=12.
@lru_cache(None)
def texture(c):
    path,(x0,y0,x1,y1)=outline(c)
    # One scalar for both axes. Reference letters individually measure 30px.
    scale=30./(y1-y0) if c in 'onx' else 50./font['head'].unitsPerEm
    assert max(x1-x0,y1-y0)*scale*RATE<SIZE-2
    sx=sy=scale
    if ROUNDED_CONTROL:  # diagnostic only: round widths/heights but leave anchors unchanged
        sx=round((x1-x0)*scale)/(x1-x0)
        sy=round((y1-y0)*scale)/(y1-y0)
    tr=Affine2D().translate(-(x1+x0)/2,-(y1+y0)/2).scale(sx*RATE,sy*RATE).translate(SIZE/2,SIZE/2)
    renderer=RendererAgg(SIZE,SIZE,72)
    gc=renderer.new_gc()
    gc.set_snap(False)
    gc.set_linewidth(0.)
    renderer.draw_path(gc,path,tr,(1.,1.,1.,1.))
    a=np.asarray(renderer.buffer_rgba())[:,:,3].copy()
    return t.tensor(a,device=D).float()/255.,64.-(y0+y1)*scale/2

@lru_cache(2)
def atlas(word):
    tex,y=zip(*(texture(c) for c in word))
    centers=t.tensor([[28.,49.5],[49.,49.5],[70.,49.5],[91.,49.5]],device=D)
    src=centers.clone()
    src[:,1]=src.new_tensor(y)
    return t.stack(tex)[:,None],centers,src

@lru_cache(None)
def xy(n):
    u,v=t.meshgrid((t.arange(120*n,device=D)+.5)/n-.5,(t.arange(100*n,device=D)+.5)/n-.5,indexing='xy')
    return t.stack([u,v,t.ones_like(u)],-1).reshape(-1,3)

def params(z):
    return z*z.new_tensor([5.,5.,.26,.12,.08])[:z.shape[-1]]
def inverse(word,z):
    _,pivot,_=atlas(word if isinstance(word,str) else word[0])
    v=params(z)
    x,y,a,s=v[:,:,:4].unbind(-1)
    r=v[:,:,4] if v.size(-1)==5 else 0.
    X,Y=(-s-r).exp(),(-s+r).exp()
    c,d=a.cos(),a.sin()
    L=t.stack([X*c,X*d,-Y*d,Y*c],-1).reshape(len(z),4,2,2)
    shift=pivot-(L*(pivot+v[:,:,:2]).unsqueeze(-2)).sum(-1)
    return t.cat([L,shift[...,None]],-1)
def compose(a):return 1-(1-a).prod(1,keepdim=True)
@lru_cache(1)
def batch_atlas(words):
    # Cache across all refinement steps. Rows must follow the target batch order.
    layers=[texture(c) for word in words for c in word]
    tex=t.stack([a for a,_ in layers])[:,None]
    src=atlas(words[0])[1].repeat(len(words),1,1)
    src[:,:,1]=src.new_tensor([y for _,y in layers]).view(-1,4)
    return tex,src

def mixed_render(words,z,n,individual=False):
    tex,src=batch_atlas(words)
    inv=inverse(words,z)
    T=t.cat([inv[...,:2],inv[...,2:]-src[...,None]],-1)*(2*RATE/SIZE)
    g=(T@xy(n).T).transpose(-1,-2).reshape(-1,100*n,120*n,2)
    layers=F.grid_sample(tex,g,align_corners=False).reshape(len(z),4,100*n,120*n)
    return F.avg_pool2d(layers if individual else compose(layers),n)

def render(word,z,n,individual=False):
    tex,_,src=atlas(word)
    inv=inverse(word,z)
    T=t.cat([inv[...,:2],inv[...,2:]-src[...,None]],-1)*(2*RATE/SIZE)
    g=(T.transpose(0,1)@xy(n).T).permute(0,1,3,2).reshape(4,-1,120*n,2)
    layers=F.grid_sample(tex,g,align_corners=False).reshape(4,len(z),100*n,120*n).transpose(0,1)
    return F.avg_pool2d(layers if individual else compose(layers),n)
def coarse_warp(word,z,a):
    inv=inverse(word,z)
    g=(inv@xy(1).T).transpose(-1,-2).reshape(-1,100,120,2)
    g=g/g.new_tensor([59.5,49.5])-1
    return compose(F.grid_sample(a,g,align_corners=True).reshape(len(z),4,100,120))
def center(x):
    m=x[:,0]>.5
    def mid(v):return (v.float().argmax(1)+v.shape[1]-1-v.flip(1).float().argmax(1))/2
    return t.stack([mid(m.any(1)),mid(m.any(2))],1)
def optimize(z,y,fn,steps,lr,coarse=False,wide=False):
    par=z.detach().clone().requires_grad_()
    cap=z.new_tensor([6.,6.,2.,4.,2.] if wide else [4.,4.,2.,2.,2.,2.,2.,2.])[:z.size(-1)]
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
def fit(word,y,dof):
    z=t.zeros(len(y),4,dof,device=D)
    src=render(word,z[:1],8,True)
    z[:,:,:2]=(center(y)-center(compose(src)))[:,None]/5
    layers=src[0,:,None].repeat(len(y),1,1,1)
    fn=lambda p:coarse_warp(word,p,layers)
    z,_=optimize(z,y,fn,120,.075,True)
    z,_=optimize(z,y,fn,160,.035)
    z,_=optimize(z,y,lambda p:render(word,p,4),100,.015)
    out=t.cat([render(word,w,8) for w in z.split(2)])
    return z,out

@lru_cache(512)
def layout_start(word):
    em=font['head'].unitsPerEm
    advances=[glyphs[font.getBestCmap()[ord(c)]].width/em for c in word]
    size=96/sum(advances)
    x=10.
    start=[]
    for j,c in enumerate(word):
        x0,y0,x1,y1=outline(c)[1]
        base=30*em/(y1-y0) if c in 'onx' else 50.
        k=size/base
        start.append([(x-.5+size*(x0+x1)/(2*em)-(28+21*j))/5,
                      (18.-14.5*k)/5,0.,np.log(k)/.12])
        x+=advances[j]*size-2.6
    return start

def fit_batch(words,y,dof,init="center"):
    words=tuple(words)
    assert len(words)==len(y)
    z=t.zeros(len(y),4,dof,device=D)
    # Rasterize each distinct source only once, even across folder boundaries.
    src=t.cat([source_layers(w) for w in words])
    z[:,:,:2]=(center(y)-center(compose(src)))[:,None]/5
    wide=init!='center'
    if init=='layout':
        z[:,:,:4]=z.new_tensor([layout_start(w) for w in words])
    layers=src.reshape(-1,1,100,120)
    fn=lambda p:coarse_warp(words,p,layers)
    z,_=optimize(z,y,fn,120,.075,True,wide)
    z,_=optimize(z,y,fn,160,.035,wide=wide)
    refined=[]
    # Bound memory for 4x refinement and 8x output independently of --batch.
    for i in range(0,len(y),64):
        subset=words[i:i+64]
        q,_=optimize(z[i:i+64],y[i:i+64],lambda p:mixed_render(subset,p,4),100,.015,wide=wide)
        refined.append(q)
    z=t.cat(refined)
    out=t.cat([mixed_render(words[i:i+8],z[i:i+8],8) for i in range(0,len(y),8)])
    return z,out

@lru_cache(256)
def source_layers(word):
    return render(word,t.zeros(1,4,4,device=D),8,True)
