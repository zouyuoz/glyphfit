"""Numerical regression test for mixed-word ordering and independent gradients."""
import torch as t
from renderer import D, mixed_render, render
def test_mixed_words():
    words=('iima','emma','capo','iima','vjgj')
    t.manual_seed(11)
    for d in (4,5):
        z=(t.rand(len(words),4,d,device=D)-.5).requires_grad_()
        batched=mixed_render(words,z,4)
        separate=t.cat([render(w,z[i:i+1],4) for i,w in enumerate(words)])
        t.testing.assert_close(batched,separate,atol=.0001,rtol=.0001)
        def grad(u):return t.autograd.grad(u.square().mean(),z)[0]
        t.testing.assert_close(grad(batched),grad(separate),atol=.0001,rtol=.001)
if __name__=='__main__':
    test_mixed_words()
    print('Mixed 4D and 5D rendering and gradients OK')
