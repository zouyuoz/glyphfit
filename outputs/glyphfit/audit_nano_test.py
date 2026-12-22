import audit_f_test as engine
from audit_f_test import *
engine.models[:]=['query40_b64_180k','qn_b64_300k','qn_b64_500k']
pairs=['mm','ji','lt','lj','jl','ij','ll','af','ft','tl']
def process(i):
    with np.load(cache/f'{i:08}.npz') as a:
        v=a['info'];y=v[:,:4];ov=a['geom'][:,:3].max(1)
    code=y[:,:-1].astype(int)*26+y[:,1:]
    masks=[ov>=.30,ov>=.40,(ov>=.40)&np.isin(y[:,1:3],[8,11]).any(1)&(y==9).any(1)]
    masks.extend(((code==((ord(s[0])-97)*26+ord(s[1])-97)).any(1))&(ov<.30)&(i>=1000000) for s in pairs)
    m=np.stack(masks,1)
    idx=np.flatnonzero(m.any(1))
    res=np.empty((len(idx),3,4),int)
    for j in range(0,len(idx),32):
        inputs=[]
        for row in v[idx[j:j+32]]:
            values=[(int(a)-10,int(s)*4/3) for a,s in zip(row[8:12],row[4:8])]
            inputs.append(preprocess(Image.fromarray(render(word(row[:4]),values,row[12:16].tolist())),120,100))
        x=np.stack(inputs)
        for k,s in enumerate(engine.sessions):
            res[j:j+32,k]=s.run(None,{'input1':x})[0][:,::2]-1
    bad=(res!=y[idx,None,:]).any(2)
    return np.stack([m.sum(0),*(m[idx[b]].sum(0) for b in bad.T)]),[(i+idx[k],word(y[idx[k]]),ov[idx[k]],*map(word,res[k])) for k in np.flatnonzero(bad.any(1))]
if __name__=='__main__':
    data=[];tot=0
    with mp.Pool(12,initializer=init) as pool:
        for c,rows in pool.imap_unordered(process,range(0,10000000,10000)):
            data.extend(rows);tot+=c
    for file,header,rows in [('nano_test',['subset','images','Q40','N300','N500'],zip(['overlap30','overlap40','il_j40']+pairs,*tot)),('nano_errors',['index','truth','overlap','Q40','N300','N500'],sorted(data))]:
        with (out/(file+'.csv')).open('w') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    print(tot)
