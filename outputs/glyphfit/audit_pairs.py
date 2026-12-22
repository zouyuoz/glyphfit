from audit_f_test import *
names=['mm','ji','lt','lj','jl','ij','ll','af','ft','tl']
def process(i):
    import audit_f_test as engine
    with np.load(cache/f'{i:08}.npz') as a:
        v=a['info'];y=v[:,:4]; ov=a['geom'][:,:3].max(1)
    code=y[:,:-1].astype(int)*26+y[:,1:]
    m=np.stack([((code==((ord(s[0])-97)*26+ord(s[1])-97)).any(1))&(ov<.30) for s in names],1)
    idx=np.flatnonzero(m.any(1))
    outp=[]
    for j in range(0,len(idx),32):
        inputs=[]
        for row in v[idx[j:j+32]]:
            values=[(int(a)-10,int(s)*4/3) for a,s in zip(row[8:12],row[4:8])]
            inputs.append(preprocess(Image.fromarray(render(word(row[:4]),values,row[12:16].tolist())),120,100))
        outp.extend(engine.sessions[2].run(None,{'input1':np.stack(inputs)})[0][:,::2]-1)
    bad=(np.array(outp)!=y[idx]).any(1)
    return np.stack([m.sum(0),m[idx[bad]].sum(0)]),[(i+t,word(y[t]),word(outp[k]),ov[t]) for k,t in enumerate(idx) if bad[k]]
if __name__=='__main__':
    data=[];tot=0
    with mp.Pool(12,initializer=init) as pool:
        for c,rows in pool.imap_unordered(process,range(1000000,10000000,10000)):
            data.extend(rows);tot+=c
    with (out/'pair_rates.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['pair','images','errors','ppm'])
        for label,(n,e) in zip(names,tot.T):w.writerow([label,n,e,1e6*e/n])
    with (out/'pair_errors.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['index','truth','pred','overlap']);w.writerows(sorted(data))
