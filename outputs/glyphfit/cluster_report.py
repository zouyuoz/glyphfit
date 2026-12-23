from cluster_training import *
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,roc_auc_score,adjusted_rand_score
from sklearn.tree import DecisionTreeClassifier,export_text
a=np.load(repo/'work/cluster_input.npz')
X=a['X'];ctrl=a['ctrl'];run,src,frac,w,p=a['rows'].T
main=~np.isin(run,['legacy','smoke']);normal=main&(src=='normal');hard=main&~normal
late=frac.astype(float)>.8
il=np.array([any(x+y in ('il','li') for x,y in zip(u,v)) for u,v in zip(w,p)])
print('counts',main.sum(),normal.sum(),hard.sum(),int(a['unique']))
groups={'All':main,'Normal':normal,'Generated':hard,'Normal final 20%':normal&late,'Generated final 20%':hard&late,'Smoke':run=='smoke','Legacy':run=='legacy'}
for s in sorted(set(src[hard])):groups[s]=main&(src==s)
for name in np.unique(run[main]):
 for k,m in [('normal',normal),('hard',hard)]:
    groups[name+' '+k]=m&(run==name)
    groups[name+' '+k+' late']=m&(run==name)&late
def summarize(name,m):
    return dict(group=name,n=int(m.sum()),il=int(il[m].sum()),high=int((X[m,0]>=.3).sum()),mm_count=int(X[m,8].sum()),**{c:round(float(v),4) for c,v in zip(cols,X[m].mean(0))})
save('groups',[summarize(n,m) for n,m in groups.items()])
for n,m in list(groups.items())[:5]:
 print(n,Counter(''.join(sorted((x,y))) for u,v in zip(w[m],p[m]) for x,y in zip(u,v) if x!=y).most_common(6))
sc=StandardScaler().fit(X[main,:8]);Z=sc.transform(X[:,:8]);z=Z[main]
scores=[];models={}
for k in range(2,8):
 model=KMeans(n_clusters=k,n_init=5,random_state=19).fit(z)
 models[k]=model
 scores.append(dict(k=k,silhouette=round(silhouette_score(z,model.labels_,sample_size=4000,random_state=42),4),ARI=round(adjusted_rand_score(model.labels_,KMeans(n_clusters=k,n_init=3,random_state=712).fit_predict(z)),4)))
print(scores);save('selection',scores)
model=models[max(scores,key=lambda r:r['silhouette'])['k']]
ids=model.predict(Z);base=model.predict(sc.transform(ctrl[:,:8]))
summary=[]
for j in range(model.n_clusters):
 m=main&(ids==j)
 r=summarize('C'+str(j+1),m)
 r.update(normal=int(normal[m].sum()),generated=int(hard[m].sum()),control=int((base==j).sum()),smoke=int(((run=='smoke')&(ids==j)).sum()),legacy=int(((run=='legacy')&(ids==j)).sum()))
 summary.append(r)
save('clusters',summary)
f2=np.char.startswith(run,'f2_')
def case_control(mask,b):
 return np.vstack([X[mask,:13],b[:,:13]]),np.r_[np.ones(mask.sum()),np.zeros(len(b))]
train,y=case_control(normal&~f2,ctrl[:100000]);test,t=case_control(normal&f2,ctrl[100000:])
tree=DecisionTreeClassifier(max_depth=4,min_samples_leaf=550,class_weight='balanced',random_state=95).fit(train,y)
auc=roc_auc_score(t,tree.predict_proba(test)[:,1])
print('AUC',auc)
(out/'tree.txt').write_text(export_text(tree,feature_names=cols[:13],decimals=4,show_weights=True))
leaf=tree.apply(test); leafs=[]
for j in np.unique(leaf):
 m=leaf==j
 leafs.append(dict(leaf=j,errors=int(t[m].sum()),control=int((1-t[m]).sum()),lift=round(m[t==1].mean()/m[t==0].mean(),2)))
save('leaves',leafs)
conds={'Overlap ≥30%':lambda x:x[:,0]>=.3,'Overlap ≥40%':lambda x:x[:,0]>=.4,'Middle i/l':lambda x:x[:,9]>0,'Any j':lambda x:x[:,10]>0,'mm':lambda x:x[:,8]>0,'mm & <30%':lambda x:(x[:,8]>0)&(x[:,0]<.3),'Angle gap ≥18°':lambda x:x[:,3]>=18,'Size span ≥9 pt':lambda x:x[:,2]>=9,'Min ink <200 px':lambda x:x[:,4]<200,'Middle i/l + j':lambda x:(x[:,9]*x[:,10])>0}
rows=[]
for label,fn in conds.items():
 prob=fn(ctrl).mean()
 rows.append(dict(feature=label,baseline=prob,**{k:round(fn(X[m]).mean()/prob,3) for k,m in [('normal',normal),('generated',hard),('F2',normal&f2),('late',normal&late)]}))
save('lift',rows)
np.savez(repo/'work/cluster_fit.npz',ids=ids,base=base,auc=auc,il=il)
