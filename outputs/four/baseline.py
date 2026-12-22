from refine import *
p.templates=bank()
a,b,y,_,_=batch(1024,generator(802))
net=model().eval()  # zero final layer, identity starting point
u=t.cat([estimate(net,x,d)[1] for x,d in zip(a.split(64),y.split(64))])
rows=score('identity_refine',u,y,b)
with open('baseline.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
