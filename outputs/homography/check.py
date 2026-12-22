from geometry import *
t.manual_seed(77)
bank=glyphs()
assert ImageFont.truetype('assets/SpicyRice-Regular.ttf',32).getname()[0]=='Spicy Rice'
assert {tuple(bg),(255,255,255)} <= set(rgb(bank[0]).get_flattened_data())
assert t.allclose(B.T@B,t.eye(8,dtype=t.double))
z=(t.rand(1024,8,dtype=t.double)*2-1)*t.tensor(limits)
h=geo(z)
assert (t.linalg.det(h)>0).all() and (h[:,2,:2].abs().sum(1)<.21).all()
for m,v in labels(h).items():
    assert t.allclose(decode(m,v*0),t.eye(3,dtype=t.double).expand_as(h))
    assert t.allclose(decode(m,v),h,atol=1e-10)
    assert t.autograd.gradcheck(lambda u:decode(m,u),v[:1].requires_grad_())
assert t.allclose(labels(h)['Geometric'],z)
assert t.allclose(warp(bank,t.eye(3).repeat(26,1,1)),bank,atol=2e-5)
shift=t.eye(3)[None]
shift[0,0,2]=2/127
assert t.allclose(warp(bank[:1],shift),bank[:1].roll(1,3),atol=2e-5)
assert t.autograd.gradcheck(lambda u:warp(bank[:1,:,::8,::8].double(),geo(u)),z[:1].requires_grad_(),fast_mode=True)
print('PASS: font, RGB, basis, identity, 1024 round trips, translation, decoder and warp gradients')
from train import lossfn
batch,H,_,_=sample(bank[:4].double(),4,t.Generator().manual_seed(18))
for m in names:
    for key in ['mse','std','grid','corner','pixel','multi','hybrid']:
        u=(t.randn(4,8,dtype=t.double)*.01).requires_grad_()
        loss=lossfn(m,key,u,batch,H,labels(h)[m].std(0))
        grad=t.autograd.grad(loss,u)[0]
        assert t.isfinite(grad).all() and grad.norm()>0
off=labels(h)['Corners']
assert t.allclose(project(decode('Corners',off),C.double()),C+off.view(-1,4,2))
err=t.randn_like(off)
assert t.allclose(err.square().mean(),(err@B).square().mean())
print('PASS: 28 loss gradients, corner correspondence, orthogonal MSE invariance')
