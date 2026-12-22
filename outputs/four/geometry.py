import math
import torch as t
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont

names = ['Raw','Corners','Geometric','Basis']
C = t.tensor([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
x,y = C.T
o,i = x*0,x*0+1
B = F.normalize(t.stack([t.stack(v,1).flatten() for v in
    [(i,o),(o,i),(-y,x),(x,y),(x,-y),(y,x),(x*y,o),(o,x*y)]]).double(),dim=1).T
limits = [.15,.15,math.pi/12,.15,.10,.15,.10,.10]
bg = np.array([2,109,223])

def grid(n,ref):
    a=t.linspace(-1,1,n,device=ref.device,dtype=ref.dtype)
    return t.stack(t.meshgrid(a,a,indexing='xy'),-1).reshape(-1,2)

def geo(z):
    u,v,a,s,r,k,p,q=z.unbind(1)
    X,Y=(s+r).exp(),(s-r).exp()
    c,d=a.cos(),a.sin()
    return t.stack([X*c+u*p,X*c*k-Y*d+u*q,u,X*d+v*p,X*d*k+Y*c+v*q,v,p,q,t.ones_like(p)],1).view(-1,3,3)

def project(h,points):
    w=F.pad(points,(0,1),value=1) @ h.transpose(1,2)
    return w[...,:2]/w[...,2:]

def adj(h):
    a,b,c=h.unbind(1)
    return t.stack([t.linalg.cross(b,c),t.linalg.cross(c,a),t.linalg.cross(a,b)],2)

def warp(src,h):
    g=project(adj(h),grid(src.size(-1),src)).view(len(src),src.size(-1),-1,2)
    return F.grid_sample(src,g,align_corners=True,mode='bilinear',padding_mode='zeros')

def decode(m,z):
    if m=='Geometric': return geo(z)
    if m=='Raw': return F.pad(z,(0,1)).view(-1,3,3)+t.eye(3,device=z.device,dtype=z.dtype)
    if m=='Basis': z=z@B.to(z).T
    # For a projected square, (1+p*x+q*y)*destination has no xy term.
    a,b,c,d=(C.to(z)+z.view(-1,4,2)).unbind(1)
    X=(-a+b+c-d)/4
    Y=(-a-b+c+d)/4
    M=(a-b+c-d)/4
    A=(a+b+c+d)/4
    def det(u,v): return u[:,0:1]*v[:,1:2]-u[:,1:2]*v[:,0:1]
    den=det(X,Y)
    p,q=det(M,X)/den,det(Y,M)/den
    return t.cat([t.stack([X+p*A+q*M,Y+q*A+p*M,A+p*X+q*Y],2),
                  t.cat([p,q,t.ones_like(p)],1)[:,None]],1)

def labels(h):
    u=h[:,:2,2]
    pq=h[:,2,:2]
    L=h[:,:2,:2]-u[:,:,None]*pq[:,None]
    a,b=L.unbind(2)
    X=a.norm(dim=1)
    Y=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/X
    g=t.stack([t.atan2(a[:,1],a[:,0]),(X*Y).log()/2,(X/Y).log()/2,(a*b).sum(1)/X.square()],1)
    offset=(project(h,C.to(h))-C.to(h)).flatten(1)
    return dict(Raw=(h-t.eye(3,device=h.device,dtype=h.dtype)).flatten(1)[:,:8],
                Corners=offset,Geometric=t.cat([u,g,pq],1),Basis=offset@B.to(h))

def glyphs(chars='abcdefghijklmnopqrstuvwxyz',font='assets/SpicyRice-Regular.ttf'):
    f=ImageFont.truetype(font,440)
    out=[]
    for ch in chars:
        im=Image.new('L',(1024,1024))
        ImageDraw.Draw(im).text((512,512),ch,255,font=f,anchor='mm')
        im=im.crop(im.getbbox())
        scale=min(83/im.height,90/im.width)
        im=im.resize(tuple(round(v*scale) for v in im.size),Image.Resampling.LANCZOS)
        canvas=Image.new('L',(128,128))
        canvas.paste(im,((128-im.width)//2,(128-im.height)//2))
        out.append(np.array(canvas))
    return t.tensor(np.stack(out))[:,None].float()/255

def rgb(alpha):
    return Image.fromarray(np.rint(bg+(255-bg)*alpha.detach().cpu().squeeze().numpy()[...,None]).astype('uint8'))

def sample(bank,n,rng,factor=1,ordered=False):
    idx=t.arange(n,device=bank.device)%len(bank) if ordered else t.randint(len(bank),(n,),device=bank.device,generator=rng)
    z=(2*t.rand(n,8,device=bank.device,generator=rng)-1)*bank.new_tensor(limits)*factor
    h=geo(z)
    src=bank[idx]
    return t.cat([src,warp(src,h)],1),h,idx,z
