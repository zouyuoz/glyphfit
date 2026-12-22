import torch as t, time
from train_ctc import CNNCTC,loss_ctc
from train_ocr import net
import numpy as np
t.set_num_threads(1)
x=t.randn(256,1,100,120,device='cuda')
y=t.randint(1,27,(256,4))
for mode in ('current','amp','fast','rice4'):
 m=(net('small') if mode=='rice4' else CNNCTC()).cuda().train()
 if mode in ('fast','rice4'):m.to(memory_format=t.channels_last)
 vals=[]
 for j in range(8):
  m.zero_grad(set_to_none=True)
  events=[t.cuda.Event(enable_timing=True) for _ in range(5)]
  events[0].record()
  with t.autocast('cuda',dtype=t.bfloat16,enabled=mode!='current'):
   out=m(x)
  events[1].record()
  q=out.float().detach().requires_grad_()
  loss=loss_ctc(q,y) if mode!='rice4' else t.nn.functional.cross_entropy(q.flatten(0,1),(y-1).cuda().flatten())
  events[2].record()
  loss.backward()
  events[3].record()
  out.backward(q.grad.to(out.dtype))
  events[4].record()
  t.cuda.synchronize()
  vals.append([a.elapsed_time(b) for a,b in zip(events,events[1:])])
 print(mode,np.median(vals[2:],axis=0),flush=True)
