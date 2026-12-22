from geometry import geo,warp,rgb,t,F,np,Image,ImageDraw,ImageFont
from torch import nn
import string,csv,json,sys
from pathlib import Path
D='cuda' if t.cuda.is_available() else 'cpu'
letters=string.ascii_lowercase
centers=[18,39,60,81]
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
            a=Image.new('L',(100,100))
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
    P[:,0,0]=P[:,1,1]=20/49.5
    P[:,0,2]=(a.new_tensor(centers)-49.5)/49.5
    Q=P.clone()
    Q[:,0,0]=Q[:,1,1]=49.5/20
    Q[:,0,2]=-P[:,0,2]*49.5/20
    return P@local@Q

def transform(a,z):
    H=matrices(a,z)
    return warp(a.reshape(-1,1,100,100),H.reshape(-1,3,3)).reshape_as(a)
def batch(n,g,words=None):
    idx=t.randint(26,(n,4),device=D,generator=g)
    if words:
        idx[:len(words)]=t.tensor([[letters.index(c) for c in w] for w in words],device=D)
    a=templates[idx,t.arange(4,device=D)]
    z=t.rand(n,4,8,device=D,generator=g)*2-1
    b=transform(a,z)
    return a,b,compose(b),z,idx
def model():
    layers=[nn.AvgPool2d(2)]
    for i,j in [(5,16),(16,32),(32,48),(48,64)]:
        layers.extend([nn.Conv2d(i,j,3,2,1,bias=False),nn.BatchNorm2d(j),nn.ReLU()])
    net=nn.Sequential(*layers,nn.Flatten(),nn.Linear(1024,128),nn.ReLU(),nn.Linear(128,32))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net.to(D)
def soft(a,b):
    return ((a-b).square().sum((-1,-2))/(a.square().sum((-1,-2))+b.square().sum((-1,-2))+1e-6)).mean()
def predict(net,a,y):
    return transform(a,1.25*net(t.cat([a,y],1)).reshape(-1,4,8).tanh())
def metrics(u,y):
    a,b=u>.5,y>.5
    def area(x): return x.float().sum((1,2,3))
    def edge(x): return x & (F.max_pool2d((~x).float(),3,1,1)>0)
    def match(x,y): return area(x & (F.max_pool2d(y.float(),3,1,1)>0))/area(x).clamp_min(1)
    p,q=edge(a),edge(b)
    r,s=match(p,q),match(q,p)
    iou=area(a&b)/area(a|b).clamp_min(1)
    return {'IoU':iou,'BF1':2*r*s/(r+s+1e-8),'MSE':(u-y).square().mean((1,2,3))}
def score(name,u,y,b):
    m=metrics(u,y)
    count=(b>.5).sum(1)
    overlap=(count>=2).float().sum((1,2))/(count>=1).float().sum((1,2))
    rows=[]
    for label,mask in [('all',overlap>=0),('none',overlap==0),('0-10%',(overlap>0)&(overlap<.1)),('10%+',overlap>=.1)]:
        if mask.any():
            rows.append(dict(model=name,overlap=label,n=int(mask.sum()),**{k:round(float(v[mask].mean()),6) for k,v in m.items()},IoU_P05=round(float(m['IoU'][mask].quantile(.05)),6)))
    print(rows[0],flush=True)
    return rows
def generator(seed):return t.Generator(device=D).manual_seed(seed)
def train(kind,seed,steps):
    t.manual_seed(seed)
    net=model()
    opt=t.optim.AdamW(net.parameters(),lr=.001)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    g=generator(seed+100)
    for step in range(steps):
        a,b,y,_,_=batch(64,g)
        pred=predict(net,a,y)
        u=compose(pred)
        loss=(u-y).square().mean() if kind=='pixel' else soft(u,y)
        if kind=='layers':loss=loss+.5*soft(pred,b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        opt.step()
        sched.step()
    t.save(net.state_dict(),f'{kind}_{seed}.pt')
    return net.eval()
if __name__=='__main__':
    templates=bank()
    for c in 'onx':
        m=templates[letters.index(c),1]>.5
        print(c,int(m.any(1).sum()))
    test=batch(1024,generator(802))
    a,b,y,z,idx=test
    assert (transform(a[:10],z[:10]*0)-a[:10]).abs().max()<2e-5
    rows=score('identity',compose(a),y,b)
    for seed in [17,29,41]:
        for kind in ['pixel','dice','layers']:
            key=f'{kind}_{seed}'
            if Path(key+'.pt').exists():
                net=model()
                net.load_state_dict(t.load(key+'.pt',map_location=D,weights_only=True))
                net.eval()
            else: net=train(kind,seed,800)
            with t.no_grad():
                u=compose(predict(net,a,y))
                rows+=score(key,u,y,b)
            with open('scores.csv','w') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
