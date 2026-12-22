import pilot as p
from pilot import *

def load_net(key):
    net=model()
    net.load_state_dict(t.load(key+'.pt',map_location=D,weights_only=True))
    return net.eval()

def estimate(net,a,y,steps=30):
    with t.no_grad():
        u=net(t.cat([a,y],1)).reshape(-1,4,8)
    # Fit each image independently, retaining its lowest observed pixel MSE.
    u=u.detach().requires_grad_()
    opt=t.optim.Adam([u],lr=.055)
    best=t.full((len(a),),float('inf'),device=D)
    for i in range(steps+1):
        z=1.25*u.tanh()
        layers=transform(a,z)
        img=compose(layers)
        loss=(img-y).square().mean((1,2,3))
        if i==0:
            initial=img.detach()
            best_z=z.detach().clone()
        with t.no_grad():
            better=loss<best
            best_z[better]=z[better]
            best=t.minimum(best,loss)
        if i<steps:
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
    return initial,compose(transform(a,best_z)),best_z

def run():
    p.templates=bank()
    a,b,y,z,idx=batch(1024,generator(802))
    scores=[]
    for seed in [17,29,41]:
        net=load_net("pixel_"+str(seed))
        parts=[estimate(net,x,d)[1] for x,d in zip(a.split(64),y.split(64))]
        scores+=score('pixel_refine_'+str(seed),t.cat(parts),y,b)
        with open('refined.csv','w') as f:
            writer=csv.DictWriter(f,fieldnames=scores[0]);writer.writeheader();writer.writerows(scores)
if __name__=='__main__': run()
