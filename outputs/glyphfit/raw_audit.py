"""Raw positional parameters only, with a separate historical geometry benchmark."""
import csv,json,random
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
from generate import ROOT,origins,font_sizes
from split_ocr import vocabulary
repo=ROOT.parents[1];out=repo/'reports/raw-parameters';out.mkdir(exist_ok=True,parents=True)
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def encode(w,x,d,p):
    return [ord(c)-97 for c in w]+list(x)+list(d)+list(p)
def draws():
    words=vocabulary('train');rng=random.Random(415102)
    for _ in range(200000):
        w=rng.choice(words);s=font_sizes(w)
        p=[rng.choice(s) for _ in w];d=[rng.randint(-10,10) for _ in w]
        yield encode(w,origins(w,[(a,t*4/3) for a,t in zip(d,p)]),d,p)
cache=np.load(repo/'work/cluster_input.npz');meta=cache['rows'];main=~np.isin(meta[:,0],['smoke','legacy'])
data=[]
for name in sorted(set(meta[main,0])):
    for r in map(json.loads,(ROOT/'models/hard'/name/'hard_examples.jsonl').open()):
        if r['type']=='error':
            assert (name,r['source'],r['truth'])==tuple(meta[len(data),[0,1,3]])
            data.append(encode(r['truth'],r['x'],r['clockwise_deg'],r['size_pt']))
raw=np.array(data);control=np.array(list(draws()))
norm=meta[main,1]=='normal';f2=meta[main,0]=='f2_nano_b64_500k'
train=norm&~f2;valid=norm&f2
extra=[];p=ROOT/'models/hard/f2_56_b32_2M'
for r in map(json.loads,(p/'hard_examples.jsonl').open()):
    if r['step']>24000:break
    if r['type']=='error' and r['source']=='normal':extra.append(encode(r['truth'],r['x'],r['clockwise_deg'],r['size_pt']))
print('extra',len(extra),flush=True)
A=np.r_[raw[train],control[:100000]];B=np.r_[raw[valid],control[100000:]]
y=np.arange(len(A))<train.sum();t=np.arange(len(B))<valid.sum()
G=cache['X'][main,:13];C=cache['ctrl'][:,:13]
ga=np.r_[G[train],C[:100000]];gb=np.r_[G[valid],C[100000:]]
scores=[];ranks=[]
for name,idx in [('Full',range(16)),('Letters',range(4)),('X',range(4,8)),('Angles',range(8,12)),('Sizes',range(12,16)),('No letters',range(4,16)),('No X',[*range(4),*range(8,16)]),('No angles',[*range(8),*range(12,16)]),('No sizes',range(12)),('Geometry',[])]:
    x,z=(A[:,idx],B[:,idx]) if idx else (ga,gb)
    model=HGB(max_iter=140,max_leaf_nodes=23,min_samples_leaf=80,early_stopping=False,random_state=5,categorical_features=[i<4 for i in idx] if idx else None).fit(x,y.astype(int))
    pred=model.predict_proba(z)[:,1];auc=roc_auc_score(t,pred)
    row=dict(model=name,auc=round(auc,5))
    for q in (.01,.05,.1):
        limit=np.quantile(pred[~t],1-q)
        row['recall'+str(int(q*100))]=round((pred[t]>=limit).mean(),5)
        row['control'+str(int(q*100))]=round((pred[~t]>=limit).mean(),5)
    print(row,flush=True);scores.append(row)
    if name=='Full':
        rng=np.random.default_rng(11)
        for j in range(16):
            zz=z.copy();zz[:,j]=rng.permutation(z[:,j])
            ranks.append(dict(feature=['Letter','X','Angle','Size'][j//4],position=j%4+1,drop=round(auc-roc_auc_score(t,model.predict_proba(zz)[:,1]),6)))
        extra_scores=model.predict_proba(np.array(extra))[:,1]
        print('56',roc_auc_score(np.r_[np.ones(len(extra)),np.zeros(100000)],np.r_[extra_scores,pred[~t]]),flush=True)
        fresh=~np.isin(B[:,:4]@np.array([26**3,676,26,1]),A[:,:4]@np.array([26**3,676,26,1]))
        print('unseen',t[fresh].sum(),fresh.sum(),roc_auc_score(t[fresh],pred[fresh]),flush=True)
        write('importance',ranks)
    write('performance',scores)
np.savez(repo/'work/raw_audit.npz',raw=raw,ctrl=control,norm=norm,f2=f2)
