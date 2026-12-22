"""Reproducible paired CPU ONNX test. Resume interrupted blocks automatically."""
from hard_features import ROOT, words, mask, clip
from generate import generate
from ctc_common import preprocess
import numpy as np
import multiprocessing as mp
import hashlib, time, json, random, os

seed=816320475
N=10_000_000
block=10000
root=ROOT/'models/replay/query40_50k'
dest=ROOT.parents[1]/'reports/bcd-10m'
cache=root/'test_816320475'
paths=[root/n/'custom.onnx' for n in 'BCD']
def sample(i):
    r=random.Random(f'bcd10m/{seed}/{i}')
    return generate(r.choice(words),r)

def init():
    global sessions
    import onnxruntime as ort, onnx
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    sessions=[]
    for path in paths:
        g=onnx.load(path)
        score=next(n.input[0] for n in g.graph.node if n.op_type=='ArgMax')
        g.graph.output.append(onnx.helper.make_tensor_value_info(score,onnx.TensorProto.FLOAT,[None,4,26]))
        sessions.append(ort.InferenceSession(g.SerializeToString(),opt,providers=['CPUExecutionProvider']))

def run(start):
    result=cache/f'{start:08}.npz'
    info=np.empty((block,16),np.uint8)
    geom=np.empty((block,7),np.float32)
    pred=np.empty((block,3,4),np.uint8)
    margin=np.empty((block,3),np.float32)
    for off in range(0,block,32):
        stop=min(off+32,block)
        x=np.empty((stop-off,1,100,120),np.float32)
        for j in range(off,stop):
            im,m=sample(start+j)
            x[j-off]=preprocess(im,120,100)
            w,p,d,xs=m['word'],m['size_pt'],m['clockwise_deg'],m['x']
            info[j]=[ord(c)-97 for c in w]+p+[v+10 for v in d]+xs
            ink=[((mask(c,t,v)<<u)>>32)&clip for c,t,v,u in zip(w,p,d,xs)]
            area=[a.bit_count() for a in ink]
            geom[j]=[(ink[k]&ink[k+1]).bit_count()/min(area[k:k+2]) for k in range(3)]+[(a&((ink[k-1] if k else 0)|(ink[k+1] if k<3 else 0))).bit_count()/area[k] for k,a in enumerate(ink)]
        for k,s in enumerate(sessions):
            ids,z=s.run(None,{'input1':x})
            assert not ids[:,1::2].any() and np.array_equal(ids[:,::2]-1,z.argmax(2))
            pred[off:stop,k]=ids[:,::2]-1
            prob=np.exp(z-z.max(-1,keepdims=True))
            prob/=prob.sum(-1,keepdims=True)
            two=np.partition(prob,-2,axis=2)
            margin[off:stop,k]=(two[:,:,-1]-two[:,:,-2]).min(1)
    tmp=result.with_suffix('.tmp.npz')
    np.savez(tmp,info=info,geom=geom,pred=pred,margin=margin)
    tmp.replace(result)
    return start

if __name__=='__main__':
    import onnxruntime as ort
    assert len(words)==45691
    dest.mkdir(parents=True,exist_ok=True)
    cache.mkdir(exist_ok=True)
    meta=dict(seed=seed,images=N,words=len(words),ort=ort.__version__,batch=32,
              sha256={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    f=dest/'manifest.json'
    if f.exists():assert json.loads(f.read_text())==meta
    f.write_text(json.dumps(meta,indent=2))
    todo=[i for i in range(0,N,block) if not (cache/f'{i:08}.npz').exists()]
    t=time.monotonic()
    with mp.get_context('fork').Pool(17,initializer=init) as pool:
        for n,i in enumerate(pool.imap_unordered(run,todo),1):
            if n%10==0 or n==1:print(n,len(todo),round(time.monotonic()-t,1),flush=True)
