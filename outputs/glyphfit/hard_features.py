"""Recover per-glyph geometry for both historical million-image evaluations."""
import csv,json,random,multiprocessing as mp
from functools import lru_cache
import numpy as np
from generate import ROOT,font_sizes,origins,render
from split_ocr import vocabulary

out=ROOT.parents[1]/'reports/hard-examples'
tiny=ROOT/'models/tiny/overnight01/million_728613059'
mixed=ROOT/'models/small_exp1220_0321/million'
words=vocabulary('test')
sizes=lru_cache(None)(font_sizes)
clip=int.from_bytes((b'\xff'*15+b'\0'*9)*100,'little')

@lru_cache(None)
def mask(c,p,d):
    a=render(c,[(d,p*4/3)],[32])[:,:,0]>=129
    assert not a[:,0].any() and not a[:,-1].any()
    return int.from_bytes(np.pad(np.packbits(a,axis=1,bitorder='little'),((0,0),(0,9))).tobytes(),'little')

def recover(job):
    group,start=job
    rows=[]
    for i in range(start,start+5000):
        r=random.Random(f'tiny-eval/728613059/{i}' if group=='tiny' else f'204126701/test/{i}')
        w=r.choice(words)
        pts=[r.choice(sizes(w)) for _ in w]
        ang=[r.randint(-10,10) for _ in w]
        xs=origins(w,[(d,p*4/3) for d,p in zip(ang,pts)])
        assert min(xs)>=10 and max(xs)<160
        m=[(mask(c,p,d)<<(x))>>32&clip for c,p,d,x in zip(w,pts,ang,xs)]
        area=[b.bit_count() for b in m]
        assert min(area)>0
        overlap=[(m[k]&m[k+1]).bit_count()/min(area[k:k+2]) for k in range(3)]
        covered=[(b & ((m[k-1] if k else 0)|(m[k+1] if k<3 else 0))).bit_count()/area[k] for k,b in enumerate(m)]
        rows.append([ord(c)-97 for c in w]+pts+ang+xs+overlap+covered)
    return start,np.array(rows,dtype='f4')

if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    assert len(words)==45691
    with mp.Pool(7) as pool:
        for group,src in [('tiny',tiny),('mixed',mixed)]:
            y=np.load(src/'ids.npy',mmap_mode='r')[0]-1 if group=='tiny' else np.load(src/'labels.npy')
            a=np.empty((len(y),23),'f4')
            for j,(i,r) in enumerate(pool.imap_unordered(recover,[(group,i) for i in range(0,len(y),5000)])):
                assert np.array_equal(r[:,:4],y[i:i+len(r)]),i
                a[i:i+len(r)]=r
                if j%40==0: print(group,j,flush=True)
            np.save(out/(group+'.npy'),a)
