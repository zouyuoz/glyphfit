from test_iou import *
from collections import defaultdict
def report(path):
    names,ims,y=read(path)
    rows=list(csv.DictReader(open('scores.csv')))
    groups=defaultdict(list)
    cases=[]
    for i,r in enumerate(rows):
        assert names[i]==r['word']+'/'+r['file']
        pic=Image.open('predictions/'+names[i]).convert('RGB')
        m=np.array(pic)[:,:,0]>128
        a=np.array(ims[i])[:,:,0]>128
        score=(a&m).sum()/(a|m).sum()
        assert abs(float(r['IoU'])-score)<1e-10
        groups[r['word']].append(score);groups['all'].append(score)
        diff=np.full((*m.shape,3),[17,33,52],dtype=np.uint8)
        diff[m&a]=[84,107,126];diff[m&~a]=[255,134,61];diff[~m&a]=[36,233,211]
        cases.append((r['word']+'  '+r['file'].split('_')[1],score,ims[i],pic,Image.fromarray(diff)))
    with open('summary.csv','w') as f:
        w=csv.writer(f);w.writerow(['word','n','mean','median','min','max','at_least_95','at_least_99'])
        for word in sorted(groups):
            v=np.array(groups[word]);row=[word,len(v),v.mean(),np.median(v),v.min(),v.max(),int((v>=.95).sum()),int((v>=.99).sum())]
            w.writerow(row);print(row)
    def draw(items,file,cols):
        n=(len(items)+cols-1)//cols
        canvas=Image.new('RGB',(cols*400+12,68+n*139),'#edf3f8')
        pen=ImageDraw.Draw(canvas)
        def label(x,y,s,size=15):pen.text((x,y),s,font=ImageFont.truetype('DejaVuSans.ttf',size),fill='#153351')
        label(12,8,'Target    /    Reconstruction    /    Mask difference',18)
        label(12,34,'Cyan = missing     Orange = extra     Slate = overlap',14)
        for i,(title,score,*pics) in enumerate(items):
            x=12+i//n*400;yy=64+(i%n)*139
            label(x,yy,title);label(x+278,yy,f'IoU {score:.2%}')
            for k,pic in enumerate(pics):canvas.paste(pic,(x+k*125,yy+24))
        canvas.save(file)
    draw(cases,'all.png',4);draw(sorted(cases,key=lambda a:a[1])[:8],'lowest.png',2)
if __name__=='__main__':report(sys.argv[1])
