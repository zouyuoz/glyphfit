from geometry import geo,warp,rgb,t,F,np,Image,ImageDraw,ImageFont

import string,csv,json,sys
from pathlib import Path
D='cuda' if t.cuda.is_available() else 'cpu'
letters=string.ascii_lowercase
centers=[28,49,70,91]
def bank():
    font=ImageFont.truetype('assets/SpicyRice-Regular.ttf',400)
    out=[]
    for c in letters:
        im=Image.new('L',(900,900))
        ImageDraw.Draw(im).text((300,500),c,font=font,fill=255,anchor='ls')
        box=im.getbbox()
        h=30 if c in 'onx' else round((box[3]-box[1])/8)
        w=round((box[2]-box[0])/8)
        im=im.crop(box).resize((w,h),Image.Resampling.LANCZOS)
        row=[]
        for x in centers:
            a=Image.new('L',(120,100))
            a.paste(im,(x-w//2,64+round((box[1]-500)/8)))
            row.append(np.asarray(a))
        out.append(row)
    return t.tensor(np.array(out),device=D).float()/255
def compose(a): return 1-(1-a).prod(1,keepdim=True)
def matrices(a,z):
    # local coordinate origin at each short letter's nominal centre, unit 20px
    scale=a.new_tensor([5/20,5/20,.26,.12,.08,.13,.065,.065])
    local=geo((z*scale).reshape(-1,8)).view(-1,4,3,3)
    P=t.eye(3,device=D).repeat(4,1,1)
    P[:,0,0]=20/59.5
    P[:,1,1]=20/49.5
    P[:,0,2]=(a.new_tensor(centers)-59.5)/59.5
    Q=P.clone()
    Q[:,0,0]=59.5/20
    Q[:,1,1]=49.5/20
    Q[:,0,2]=-P[:,0,2]*59.5/20
    return P@local@Q

def transform(a,z):
    H=matrices(a,z)
    return warp(a.reshape(-1,1,100,120),H.reshape(-1,3,3)).reshape_as(a)
def metrics(u,y):
    a,b=u>.5,y>.5
    def area(x): return x.float().sum((1,2,3))
    def edge(x): return x & (F.max_pool2d((~x).float(),3,1,1)>0)
    def match(x,y): return area(x & (F.max_pool2d(y.float(),3,1,1)>0))/area(x).clamp_min(1)
    p,q=edge(a),edge(b)
    r,s=match(p,q),match(q,p)
    iou=area(a&b)/area(a|b).clamp_min(1)
    return {'IoU':iou,'BF1':2*r*s/(r+s+1e-8),'MSE':(u-y).square().mean((1,2,3))}
