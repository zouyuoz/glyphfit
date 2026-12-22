from hard_features import *
import gzip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LogNorm
from string import ascii_lowercase as abc
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c8d3df','text.color':'#173047','axes.titlecolor':'#173047'})
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
def fig(title,note,w=14,h=8):
    f=plt.figure(figsize=(w,h),facecolor='#f5f8fc')
    f.text(.05,.93,title,fontproperties=font,size=22)
    f.text(.05,.875,note,fontproperties=font,size=12)
    f.subplots_adjust(left=.12,right=.95,bottom=.11,top=.81,wspace=.3,hspace=.48)
    return f
def finish(f,name):
    f.savefig(out/name,dpi=150,bbox_inches='tight',pad_inches=.28)
    plt.close(f)
def heat(ax,arr,xlabels,ylabels,title,fmt='.1f',limit=None):
    ax.imshow(arr,aspect='auto',cmap='YlGnBu',vmin=0,vmax=limit)
    ax.set_xticks(range(len(xlabels)),xlabels);ax.set_yticks(range(len(ylabels)),ylabels)
    ax.set_title(title,loc='left',pad=12,weight='bold')
    for (i,j),v in np.ndenumerate(arr):
        if np.isfinite(v):
            ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=9,color='white' if v>(limit or np.nanmax(arr))*.52 else '#102239')
def text(v):return ''.join(abc[int(x)] for x in v)
def bins(x,limits):
    return np.searchsorted(limits,x,side='right')
names=list(json.loads((tiny/'manifest.json').read_text())['sha256'])
ids=np.load(tiny/'ids.npy')-1
models=names+['mixed']
labels=[*names,'mixed','Latin48','Alnum64']
groups=['query-xs','query-xxs','query-nano','query-union','tiny-union','mixed']
over=['0','0–5','5–10','10–20','20–30','30–40','40+']
limits=[1e-8,.05,.10,.20,.30,.40]
summary=[];stats=[];conf=[];features=[];pairs=[];detail=[];cross=[];mats={};bads={}
for cohort,src in [('tiny',tiny),('mixed',mixed)]:
    a=np.load(out/(cohort+'.npy'),mmap_mode='r')
    y=a[:,:4].astype(int)
    p=a[:,4:8];d=a[:,8:12];x=a[:,12:16];ov=a[:,16:19].max(1);cov=a[:,19:23]
    if cohort=='tiny':
        assert np.array_equal(y,ids[0])
        preds=dict(zip(names,ids[1:]))
    else:
        preds={'mixed':np.load(src/'mixed.npy')}
    masks={k:v!=y for k,v in preds.items()}
    err={k:v.any(1) for k,v in masks.items()}
    if cohort=='tiny':
        for n,keys in [('query-union',names[6:9]),('tiny-union',names)]:
            masks[n]=np.logical_or.reduce([masks[k] for k in keys])
            err[n]=masks[n].any(1)
        nfail=np.sum(list(err[k] for k in names),axis=0)
        print('failure histogram',np.bincount(nfail))
        save('agreement.csv',[dict(models_wrong=i,images=int((nfail==i).sum())) for i in range(13)])
        print('query all',np.logical_and.reduce([err[k] for k in names[6:9]]).sum())
        shared=np.array([[100*(err[k]&err[l]).sum()/err[k].sum() for l in names] for k in names])
        f=fig('同一張圖，哪些模型也會答錯？','每列以該模型的錯圖為分母，數字為另一模型也答錯的百分比。只比較同一批 100 萬張 Tiny 測試圖。',13,10)
        ax=f.subplots();heat(ax,shared,names,names,'Conditional error overlap (%)','.0f',100);ax.tick_params(axis='x',labelrotation=35);finish(f,'05-agreement.png')
    else:
        ext=np.zeros((2,len(y)),bool)
        with gzip.open(ROOT/'models/trio/ddddocr156/predictions.csv.gz','rt') as f:
            for j,r in enumerate(csv.DictReader(f)):
                i=int(r['index']);assert j==i and r['truth']==text(y[i])
                ext[:,i]=[r[k+'_ddd']!=r['truth'] for k in labels[-2:]]
        assert j==999999 and ext.sum(1).tolist()==[199876,529768]
        err.update(zip(labels[-2:],ext))
    bads.update(err)
    expected={r['model']:int(r['errors']) for r in csv.DictReader((src/'accuracy.csv').open())}
    for k,v in preds.items():
        assert err[k].sum()==expected[k]
        i,j=np.where(masks[k])
        mat=np.bincount(y[i,j]*26+v[i,j],minlength=676).reshape(26,26)
        mats[k]=mat
        for u,t in zip(*np.where(mat)):
            conf.append(dict(model=k,truth=abc[u],predicted=abc[t],errors=mat[u,t]))
        summary.append(dict(model=k,errors=int(err[k].sum()),char_errors=len(i),middle=int(((j==1)|(j==2)).sum()),il=mat[8,11]+mat[11,8],overlap30=int((err[k]&(ov>=.30)).sum()),**{f'pos{z+1}':int((j==z).sum()) for z in range(4)}))
        for t in np.flatnonzero(err[k]):
            detail.append(dict(model=k,index=t,truth=text(y[t]),predicted=text(v[t]),pt=' '.join(map(str,p[t].astype(int))),degrees=' '.join(map(str,d[t].astype(int))),origins=' '.join(map(str,x[t].astype(int))),max_overlap=ov[t],max_covered=cov[t].max()))
    dif=np.abs(np.diff(d,axis=1)).max(1)
    has_il=((y[:,1:3]==8)|(y[:,1:3]==11)).any(1)
    has_j=(y==9).any(1)
    angle=bins(dif,[5,10,15,18])
    ob=bins(ov,limits)
    specs=[('overlap',ob,over),('angle_gap',angle,['0–4','5–9','10–14','15–17','18–20']),
           ('max_covered',bins(cov.max(1),limits),over),
           ('min_gap',bins(np.diff(x,axis=1).min(1),[10,14,18,22]),['<10','10–13','14–17','18–21','22+']),
           ('size_span',bins(np.ptp(p,axis=1),[3,5,7,9]),['0–2','3–4','5–6','7–8','9+']),
           ('mean_pt',bins(p.mean(1),[25,30,35,40]),['<25','25–29','30–34','35–39','40+']),
           ('middle_il',has_il.astype(int),['no','yes']),('j',has_j.astype(int),['no','yes']),
           ('il_and_j',2*has_il+has_j,['neither','j only','middle i/l only','both'])]
    for feature,code,tags in specs:
        base=np.bincount(code,minlength=len(tags))
        for k,b in err.items():
            counts=np.bincount(code[b],minlength=len(tags))
            for tag,n,e in zip(tags,base,counts):
                if n:stats.append(dict(model=k,feature=feature,bin=tag,images=n,errors=e,ppm=e*1e6/n,lift=e*1e6/n/b.sum()))
    for feature,code,offset in [('letter',y,0),('angle',d.astype(int)+10,10),('font_pt',p.astype(int),0),('covered',bins(cov,limits),0)]:
        for pos in range(4):
            col=code[:,pos];base=np.bincount(col)
            for k,b in masks.items():
                hits=np.bincount(col[b[:,pos]],minlength=len(base))
                for z in np.flatnonzero(base):
                    tag=abc[z] if feature=='letter' else over[z] if feature=='covered' else z-offset
                    features.append(dict(model=k,position=pos+1,feature=feature,bin=tag,glyphs=base[z],errors=hits[z],ppm=1e6*hits[z]/base[z]))
    code=y[:,:-1]*26+y[:,1:]
    for k in err:
        for pos in range(3):
            base=np.bincount(code[:,pos],minlength=676)
            hits=np.bincount(code[err[k],pos],minlength=676)
            for z in np.flatnonzero(base):
                pairs.append(dict(model=k,position=pos+1,pair=abc[z//26]+abc[z%26],images=base[z],errors=hits[z],ppm=1e6*hits[z]/base[z]))
    for k in err:
        for z in range(5):
            base=np.bincount(ob[angle==z],minlength=7)
            hits=np.bincount(ob[(angle==z)&err[k]],minlength=7)
            for tag,n,e in zip(over,base,hits):
                cross.append(dict(model=k,angle_gap=specs[1][2][z],overlap=tag,images=n,errors=e,ppm=e*1e6/n if n else np.nan))
for file,rows in [('summary',summary),('image_bins',stats),('glyph_bins',features),('pairs',pairs),('confusions',conf),('errors',detail),('geometry',cross)]:
    save(file+'.csv',rows)
