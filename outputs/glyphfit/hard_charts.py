"""Plot hard_report.py tables. Execute after the feature and table scripts."""
exec(open(__file__.replace('hard_charts.py','hard_report.py')).read().split('summary=[]')[0])
def read(name):
    return list(csv.DictReader((out/(name+'.csv')).open()))
s=read('summary');stats=read('image_bins');glyph=read('glyph_bins');pairs=read('pairs');cross=read('geometry')
def rows(k,col):return [r for r in stats if r['model']==k and r['feature']==col]
def vals(k,col):return [float(r['lift']) for r in rows(k,col)]
f=fig('錯誤集中在哪個位置？','左圖為每百萬張的整串錯誤數（對數軸）。中圖與右圖以錯誤字母數為分母。mixed 使用另一批圖片。',16,8)
ax,b,c=f.subplots(1,3,gridspec_kw={'width_ratios':[1.3,1.4,1]})
idx=np.arange(len(s));nums=[int(r['errors']) for r in s]
ax.barh(idx,nums,color=['#018578' if n.startswith('query') else '#4277a6' for n in models])
ax.set_yticks(idx,models);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(1,40000);ax.bar_label(ax.containers[0],padding=4);ax.set_title('Wrong strings / 1M')
heat(b,np.array([[100*int(r['pos'+str(j)])/int(r['char_errors']) for j in range(1,5)] for r in s]),list('1234'),['']*13,'Position share (%)')
v=[100*int(r['il'])/int(r['char_errors']) for r in s];c.barh(idx,v,color='#e1844a');c.set_yticks([]);c.invert_yaxis();c.set_xlim(0,105);c.bar_label(c.containers[0],fmt='%.1f',padding=3);c.set_title('i / l confusion (%)')
for a in [ax,c]:a.margins(y=0)
finish(f,'01-models.png')
f=fig('哪些形變最常伴隨錯誤？','數字為各區間的整串錯誤率 ÷ 該模型整體錯誤率，1 代表平均。色階上限 10 倍，數字保留原值。底部兩列為外部模型。',18,10)
f.subplots_adjust(wspace=.42)
for ax,(key,title) in zip(f.subplots(2,2).flat,[('overlap','Max pair overlap (%)'),('angle_gap','Max angle difference (degrees)'),('size_span','Font size range (pt)'),('min_gap','Min origin spacing (px)')]):
    heat(ax,np.array([vals(k,key) for k in labels]),[r['bin'] for r in rows('query-xs',key)],labels,title,'.1f',10)
finish(f,'02-geometry-lift.png')
f=fig('Query 系列  /  100 張不重複錯圖','任一 Query 答錯即計一次。左圖比較樣本占比，右圖比較區間錯誤率。熱圖為每百萬張的錯圖數，括號為實際錯圖數。',16,10)
f.subplots_adjust(hspace=.6,wspace=.35)
ax,b,c,e=f.subplots(2,2).flat
for axis,key,title in [(ax,'overlap','Max pair overlap (%)'),(b,'il_and_j','Middle i/l and j anywhere')]:
    rr=rows('query-union',key);z=np.arange(len(rr))
    if axis==ax:
        axis.bar(z-.19,[int(r['images'])/10000 for r in rr],.38,label='All images',color='#7597bd')
        axis.bar(z+.19,[int(r['errors']) for r in rr],.38,label='Error images',color='#c55728')
        axis.legend();axis.set_ylabel('Share (%)')
    else:
        axis.bar(z,[float(r['ppm']) for r in rr],color='#098579');axis.bar_label(axis.containers[0],fmt='%.0f');axis.set_ylabel('Errors / 1M');axis.margins(y=.17)
    axis.set_xticks(z,[r['bin'] for r in rr]);axis.set_title(title)
for axis,k in [(c,'query-union'),(e,'mixed')]:
    rr=[r for r in cross if r['model']==k]
    v=np.array([float(r['ppm']) for r in rr]).reshape(5,7)
    axis.imshow(np.log10(1+v),cmap='YlGnBu',aspect='auto',vmin=0,vmax=4.5)
    axis.set_xticks(range(7),over);axis.set_yticks(range(5),[r['angle_gap'] for r in rr[::7]])
    axis.set_xlabel('Max pair overlap (%)');axis.set_ylabel('Max angle gap (deg)');axis.set_title(k+'  /  errors per million (count)')
    for z,r in enumerate(rr):
        n=int(r['errors']);m=float(r['ppm'])
        axis.text(z%7,z//7,f'{m:,.0f}\n({n})',ha='center',va='center',fontsize=9,color='white' if m>300 else '#152439')
finish(f,'03-query-risk.png')
f=fig('相鄰字母與誤判  /  Query 系列','左圖合併三個相鄰位置，以字母對出現次數為分母，色階為每萬次出現的錯圖次數。右圖統計三模型的 123 次字母錯誤。',17,9)
f.subplots_adjust(wspace=.27)
ax,b=f.subplots(1,2,gridspec_kw={'width_ratios':[1.5,1]})
rr=[r for r in pairs if r['model']=='query-union']
mat=lambda key:np.array([int(r[key]) for r in rr]).reshape(3,26,26).sum(0)
rate=mat('errors')*10000/mat('images')
im=ax.imshow(rate,cmap='YlGnBu',vmin=0,vmax=20);ax.set_xticks(range(26),list(abc));ax.set_yticks(range(26),list(abc));ax.set_xlabel('Right letter');ax.set_ylabel('Left letter');f.colorbar(im,ax=ax,shrink=.7)
for i,j in zip(*np.where(rate>=9)):ax.text(j,i,f'{rate[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if rate[i,j]>11 else 'black')
from collections import Counter
co=Counter()
for r in read('confusions'):
    if r['model'].startswith('query'):co[r['truth']+' → '+r['predicted']]+=int(r['errors'])
names2,counts=zip(*co.most_common(13));b.barh(names2,counts,color='#007e78');b.invert_yaxis();b.bar_label(b.containers[0],padding=3);b.set_title('Ground truth → prediction')
finish(f,'04-pairs.png')
f=fig('字母本身的角度、大小與重疊','每百萬個字母的錯誤數。Query 以同一位置任一模型有錯計算，個別模型另列。字型大小以實際 pt 分組。',17,9)
f.subplots_adjust(wspace=.33)
for ax,(key,title) in zip(f.subplots(2,2).flat,[('angle','Rotation (deg)'),('font_pt','Font size (pt)'),('covered','Ink shared with neighbors (%)'),('letter','Ground-truth letter')]):
    for k,col in zip(['query-union','mixed','dense-xs','dw-nano'],['#00786b','#bf4c18','#4256bd','#838892']):
        counts={}
        for r in glyph:
            if r['feature']!=key or r['model']!=k:continue
            z=r['bin']
            if key=='angle':z=int(z)
            if key=='font_pt':z=int(z)//5*5
            counts.setdefault(z,np.zeros(2));counts[z]+=[int(r['errors']),int(r['glyphs'])]
        keys=over if key=='covered' else sorted(counts)
        keys=[z for z in keys if counts[z][1]>=1000]
        ax.plot(keys,[1e6*counts[z][0]/counts[z][1] for z in keys],'.-',label=k,color=col)
    ax.set_title(title if key!='font_pt' else title+'  /  5 pt bins, lower bound')
    ax.set_yscale('symlog',linthresh=1);ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8)
finish(f,'06-glyphs.png')
a=np.load(out/'tiny.npy',mmap_mode='r')
q=(ids[7:10]!=ids[0]).any((0,2));assert q.sum()==100
il=np.isin(ids[0,:,1:3],[8,11]).any(1);j=(ids[0]==9).any(1);ov=a[:,16:19].max(1)
rows2=[]
for desc,mask in [('all',np.ones(len(q),bool)),('middle i/l and j',il&j),('other',~(il&j)),('no middle i/l',~il)]:
    for title,sub in [('<30',ov<.30),('30+',ov>=.30),('40+',ov>=.40)]:
        n=(mask&sub).sum();e=(mask&sub&q).sum()
        rows2.append(dict(group=desc,overlap=title,images=n,errors=e,ppm=e*1e6/n))
save('strata.csv',rows2)
print(co)
from generate import generate
fails=(ids[1:]!=ids[0]).any(2)
f=fig('三款 Query 都答錯的 6 張圖','標題依序是正解、圖片索引與答錯的 Tiny 模型數。下方列出 XS、XXS、Nano 的預測。',13,8)
f.subplots_adjust(left=.06,right=.94,hspace=.55,top=.76,bottom=.09)
for ax,i in zip(f.subplots(2,3).flat,np.flatnonzero(fails[6:9].all(0))):
    rng=random.Random(f'tiny-eval/728613059/{i}')
    w=rng.choice(words)
    ax.imshow(generate(w,rng)[0],interpolation='nearest')
    ax.set_title(f'{w}   /   #{i}   /   {fails[:,i].sum()} of 12',fontfamily='monospace',fontsize=13)
    ax.set_xlabel('   '.join(text(row) for row in ids[7:10,i]),fontfamily='monospace',color='#af4024',fontsize=13)
    ax.set_xticks([]);ax.set_yticks([])
finish(f,'07-common-errors.png')
