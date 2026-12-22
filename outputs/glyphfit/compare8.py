from run import ROOT,save,csv,np,json
root=ROOT/'rule8_results'
def read(path,col='IoU',mode=None):
    with path.open() as f:
        return {(r['word'],r['file']):float(r[col]) for r in csv.DictReader(f) if mode is None or r['mode']==mode}
base=ROOT/'results/20261220-010039-280775'
data={'baseline16':read(base/'scores.csv','IoU_4')}
for folder in ['advance','rotated']:
    for mode in ['continuous','integer']:
        data[folder+'_'+mode]=read(root/folder/'scores.csv',mode=mode)
data['discrete']=read(root/'rotated/discrete/scores.csv')
keys=sorted(data['baseline16'])
stats=[]
for label,d in data.items():
    assert sorted(d)==keys
    u=np.array(list(d.values()))
    stats.append(dict(model=label,n=len(u),mean=u.mean(),median=np.median(u),p05=np.percentile(u,5),minimum=u.min(),ge99=sum(u>=.99),ge98=sum(u>=.98),lt95=sum(u<.95)))
save(root/'comparison.csv',stats)
save(root/'paired.csv',[dict(word=k[0],file=k[1],**{l:d[k] for l,d in data.items()}) for k in keys])
print(sorted(data['rotated_continuous'].items(),key=lambda x:x[1])[:4])
