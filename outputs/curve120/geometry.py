import math
import torch as t
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont

bg = np.array([2,109,223])

def geo(z):
    u,v,a,s,r,k,p,q=z.unbind(1)
    X,Y=(s+r).exp(),(s-r).exp()
    c,d=a.cos(),a.sin()
    return t.stack([X*c+u*p,X*c*k-Y*d+u*q,u,X*d+v*p,X*d*k+Y*c+v*q,v,p,q,t.ones_like(p)],1).view(-1,3,3)

def adj(h):
    a,b,c=h.unbind(1)
    return t.stack([t.linalg.cross(b,c),t.linalg.cross(c,a),t.linalg.cross(a,b)],2)


from functools import lru_cache
@lru_cache(None)
def xy(device):
    x=t.linspace(-1,1,120,device=device)
    y=t.linspace(-1,1,100,device=device)
    return F.pad(t.stack(t.meshgrid(x,y,indexing='xy'),-1).reshape(-1,2),(0,1),value=1)
def warp(src,h):
    w=adj(h) @ xy(src.device).T
    g=(w[:,:2]/w[:,2:]).transpose(1,2).reshape(-1,100,120,2)
    return F.grid_sample(src,g,align_corners=True)

def rgb(alpha):
    return Image.fromarray(np.rint(bg+(255-bg)*alpha.detach().cpu().squeeze().numpy()[...,None]).astype('uint8'))

