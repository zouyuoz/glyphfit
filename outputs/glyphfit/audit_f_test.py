"""Paired F checkpoints evaluated on disjoint slices of the BCD test cache."""
import csv,multiprocessing as mp
import numpy as np
from PIL import Image
from bcd_eval import cache,ROOT,preprocess
from generate import render
out=ROOT.parents[1]/'reports/f-audit'
models=['query40_f20k','query40_f50k','query40_b64_180k']
def init():
    global sessions
    import onnxruntime as ort
    op=ort.SessionOptions()
    op.intra_op_num_threads=op.inter_op_num_threads=1
    sessions=[ort.InferenceSession(str(ROOT/'models/hard'/n/'custom.onnx'),op,providers=['CPUExecutionProvider']) for n in models]
def word(ids):return ''.join(chr(int(z)+97) for z in ids)
def run(i):
    with np.load(cache/f'{i:08}.npz') as a:
        v=a['info']; geom=a['geom']; y=v[:,:4]; old=(a['pred']!=y[:,None,:]).any(2)
    ov=geom[:,:3].max(1)
    sample=(ov>=.3) | old.any(1) | (i<1000000)
    idx=np.flatnonzero(sample)
    res=np.empty((len(idx),3,4),'u1')
    for j in range(0,len(idx),32):
        inputs=[]
        for row in v[idx[j:j+32]]:
            values=[(int(a)-10,int(s)*4/3) for a,s in zip(row[8:12],row[4:8])]
            im=Image.fromarray(render(word(row[:4]),values,row[12:16].tolist()))
            inputs.append(preprocess(im,120,100))
        x=np.stack(inputs)
        for k,s in enumerate(sessions):
            res[j:j+32,k]=s.run(None,{'input1':x})[0][:,::2]-1
    missed=(res!=y[idx,None,:]).any(2)
    records=[]
    for j in np.flatnonzero(missed.any(1)|old[idx].any(1)):
        r=idx[j]
        records.append([i+r,word(y[r]),float(ov[r]),''.join(c for c,m in zip('BCD',old[r]) if m),*[word(p) for p in res[j]]])
    def counts(m):
        return [int(m.sum()),*old[idx[m]].sum(0),*missed[m].sum(0)]
    il=np.isin(y[idx,1:3],[8,11]).any(1)
    jay=(y[idx]==9).any(1)
    high=ov[idx]>=.3
    ext=ov[idx]>=.4
    return records,np.array([counts(m) for m in [i+idx<1000000,(i+idx<1000000)&~high,high,ext,ext&il&jay,high&~il,old[idx].any(1)]])
if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    rows=[];tot=0
    with mp.Pool(16,initializer=init) as pool:
        for n,(data,c) in enumerate(pool.imap_unordered(run, list(range(1000000,10000000,10000))+list(range(0,1000000,10000))),1):
            tot+=c;rows+=data
            if n%100==0:print(n,tot[0],flush=True)
    with (out/'test_errors.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['index','truth','overlap','old_errors','F20','F50','F180']);w.writerows(sorted(rows))
    with (out/'test.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['subset','n','B','C','D','F20','F50','F180'])
        for label,c in zip(['uniform1M','uniform1M_under30','overlap30','overlap40','il_j_40','no_middle_il_30','BCD_errors'],tot):w.writerow([label,*c])
    print(tot)
