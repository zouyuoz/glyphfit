"""Summarize paired predictions. Run with work/env/bin/python after bcd_eval.py."""
import csv, json, math, argparse
from string import ascii_lowercase as abc
from collections import Counter
from itertools import combinations
import numpy as np
from bcd_eval import ROOT,cache,dest,N,seed,block,sample
from hard_features import words

arms='BCD'
names=['B','C','D','union','all']
def tag(k):
    return ''.join(m for i,m in enumerate(arms) if k & (1<<i)) or 'none'
def word(a):
    return ''.join(abc[int(v)] for v in a)
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def wilson(e,n):
    if n==0:return (0,0)
    z=1.96
    x=e/n
    a=(x+z*z/2/n)/(1+z*z/n)
    b=z*math.sqrt(x*(1-x)/n+z*z/4/n/n)/(1+z*z/n)
    return max(0,a-b)*1e6,(a+b)*1e6
def paired(x,y):
    # Exact two-sided binomial test of the discordant image counts.
    return min(1.,2*sum(math.comb(x+y,i) for i in range(min(x,y)+1))/2**(x+y))
def cuts(a,limits):
    return np.searchsorted(np.array(limits,dtype=a.dtype),a,side='right')
def counts(y):
    return np.bincount(y,minlength=26)
def accumulate(folder,files):
    n=block*len(files)
    info=np.empty((n,16),'u1')
    geom=np.empty((n,7),'f4')
    pred=np.empty((n,3,4),'u1')
    margin=np.empty((n,3),'f4')
    indices=np.zeros(len(files),int)
    for j,path in enumerate(files):
        indices[j]=int(path.stem)
        with np.load(path) as a:
            for k,v in [('info',info),('geom',geom),('pred',pred),('margin',margin)]:
                v[j*block:(j+1)*block]=a[k]
    assert np.isfinite(margin).all() and np.isfinite(geom).all() and pred.max()<26
    y=info[:,:4]
    freq=np.bincount(y.astype('i4')@np.array([26**3,676,26,1],dtype='i4'),minlength=26**4)
    ix=np.flatnonzero(freq)
    assert set(''.join(abc[i//26**p%26] for p in (3,2,1,0)) for i in ix)<=set(words)
    if n==N:assert len(ix)==len(words)
    summary=dict(images=n,unique_words=len(ix),min_per_word=int(freq[ix].min()),max_per_word=int(freq.max()))
    print(summary,flush=True)
    (folder/'coverage.json').write_text(json.dumps(summary,indent=2))
    wrong=pred!=y[:,None,:]
    bad=wrong.any(2)
    near=(~bad)&(margin<.5)
    code=bad[:,0].astype('u1')+2*bad[:,1]+4*bad[:,2]
    ms=[*bad.T,code!=0,code==7]
    hit=[np.flatnonzero(k) for k in ms]
    distinct=np.bincount(code,minlength=8)
    write(folder/'intersections.csv',[dict(wrong=tag(i),images=m) for i,m in enumerate(distinct)])
    tests=[]
    for i,j in combinations(range(3),2):
        e1,e2=bad[:,i],bad[:,j]
        both=int((e1&e2).sum())
        x,y2=len(hit[i])-both,len(hit[j])-both
        tests.append(dict(pair=arms[i]+arms[j],both=both,first_wrong_only=x,second_wrong_only=y2,
                          jaccard=both/max(1,both+x+y2),p_exact=paired(x,y2)))
    write(folder/'paired.csv',tests)
    print(distinct,tests,flush=True)
    rows=[];conf=[];pos=[];pairs=[];stats=[];joint=[];letter=[]
    for k,arm in enumerate(arms):
        ids,loc=np.where(wrong[:,k])
        mat=np.bincount(y[ids,loc].astype(int)*26+pred[ids,k,loc],minlength=676).reshape(26,26)
        e=len(hit[k])
        lo,hi=wilson(e,n)
        rows.append(dict(model=arm,images=n,errors=e,exact=1-e/n,ppm=1e6*e/n,low95=lo,high95=hi,
                         char_errors=len(loc),char_accuracy=1-len(loc)/(n*4),il=mat[8,11]+mat[11,8],
                         middle=int(np.isin(loc,[1,2]).sum()),near_miss=int(near[:,k].sum()),
                         high_conf_wrong=int((margin[hit[k],k]>=.5).sum())))
        for c,d in zip(*mat.nonzero()):
            conf.append(dict(model=arm,truth=abc[c],pred=abc[d],count=mat[c,d]))
        for j in range(4):
            col=ids[loc==j]
            pos.append(dict(model=arm,position=j+1,errors=len(col),pct=100*len(col)/max(1,len(loc))))
            for c,(total,mis) in enumerate(zip(counts(y[:,j]),counts(y[col,j]))):
                letter.append(dict(model=arm,position=j+1,letter=abc[c],images=total,errors=mis,ppm=1e6*mis/total))
    print(rows,flush=True)
    for file,r in [('summary',rows),('confusion',conf),('position',pos),('letter',letter)]:
        write(folder/(file+'.csv'),r)
    ov=geom[:,:3].max(1)
    cover=geom[:,3:].max(1)
    delta=np.abs(np.diff(info[:,8:12].astype('i2'),axis=1)).max(1)
    span=np.ptp(info[:,4:8],axis=1)
    spacing=np.diff(info[:,12:16].astype('i2'),axis=1).min(1)
    il=((y[:,1:3]==8)|(y[:,1:3]==11)).any(1)
    jay=(y==9).any(1)
    high=ov>=.30
    ol=['0','0–5','5–10','10–20','20–30','30–40','40+']
    dl=['0–4','5–9','10–14','15–17','18–20']
    ob=cuts(ov,[1e-8,.05,.1,.2,.3,.4])
    db=cuts(delta,[5,10,15,18])
    def measure(feature,idx,tags):
        base=np.bincount(idx,minlength=len(tags))
        for name,ix in zip(names,hit):
            cnt=np.bincount(idx[ix],minlength=len(tags))
            for label,total,e in zip(tags,base,cnt):
                if not total: continue
                lo,hi=wilson(e,total)
                stats.append(dict(model=name,feature=feature,bin=label,images=total,errors=e,
                                 ppm=1e6*e/total,lift=e*n/(total*max(1,len(ix))),
                                 low95=lo,high95=hi,share=e/max(1,len(ix))))
    measure('overlap',ob,ol)
    measure('covered',cuts(cover,[1e-8,.05,.1,.2,.3,.4]),ol)
    measure('angle',db,dl)
    measure('size_span',cuts(span,[3,5,7,9]),['0–2','3–4','5–6','7–8','9+'])
    measure('spacing',cuts(spacing,[10,14,18,22]),['<10','10–13','14–17','18–21','22+'])
    measure('combo',il*2+jay,['neither','j only','i/l only','both'])
    measure('strata',(il&jay)*2+high,['other <30','other 30+','i/l+j <30','i/l+j 30+'])
    for rule,cond in [('high',high),('extreme',ov>=.40),('il_j_40',il&jay&(ov>=.40)),
                      ('no_il_high',~il&high),('rotated',delta>=18),('size9',span>=9)]:
        measure(rule,cond.astype('u1'),['no','yes'])
    combined=db*7+ob
    base=np.bincount(combined,minlength=35)
    for name,ix in zip(names,hit):
        cnt=np.bincount(combined[ix],minlength=35)
        for i,(total,e) in enumerate(zip(base,cnt)):
            joint.append(dict(model=name,angle=dl[i//7],overlap=ol[i%7],images=total,errors=e,
                              ppm=1e6*e/max(1,total)))
    for j in range(3):
        pair=y[:,j].astype('i2')*26+y[:,j+1]
        base=np.bincount(pair,minlength=676)
        for name,ix in zip(names,hit):
            cnt=np.bincount(pair[ix],minlength=676)
            for z in np.flatnonzero(base):
                pairs.append(dict(model=name,position=j+1,pair=abc[z//26]+abc[z%26],images=base[z],
                                  errors=cnt[z],ppm=1e6*cnt[z]/base[z]))
    for file,r in [('bins',stats),('angle_overlap',joint),('pairs',pairs)]:
        write(folder/(file+'.csv'),r)
    # Save one row per input, including all three predictions, for paired review.
    detail=[]
    for i in np.flatnonzero((code!=0)|near.any(1)):
        index=int(indices[i//block]+i%block)
        row=dict(index=index,truth=word(y[i]),wrong=tag(code[i]),
                 near=''.join(a for k,a in enumerate(arms) if near[i,k]) or 'none')
        for k,arm in enumerate(arms):
            row[arm]=word(pred[i,k])
            row[arm+'_margin']=float(margin[i,k])
        row.update(size_pt=info[i,4:8].tolist(),clockwise_deg=(info[i,8:12].astype(int)-10).tolist(),
                   x=info[i,12:16].tolist(),overlap=geom[i,:3].tolist(),coverage=geom[i,3:].tolist(),
                   max_overlap=ov[i],angle_gap=delta[i],size_span=span[i],min_spacing=spacing[i])
        detail.append(row)
    write(folder/'errors.csv',[r for r in detail if r['wrong']!='none'])
    write(folder/'near_miss.csv',[r for r in detail if r['near']!='none'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',type=int)
    a=parser.parse_args()
    files=sorted(cache.glob('[0-9]'*8+'.npz'))
    folder=dest
    if a.preview:
        files=files[:a.preview]
        folder=ROOT.parents[1]/'work/bcd-preview'
        folder.mkdir(exist_ok=True)
    else:
        assert len(files)*block==N
    accumulate(folder,files)
