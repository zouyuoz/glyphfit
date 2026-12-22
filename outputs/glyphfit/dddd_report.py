"""Compare previous and actual ddddocr predictions, then time on identical inputs."""
import csv,gzip,time,io,json
from collections import Counter
import numpy as np
from dddd_compare import trio,dest,names,reader,sample,vocabulary
from trio_report import distance

def save(file,rows):
    with (dest/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def report():
    results=[Counter(),Counter()]
    words=Counter()
    with gzip.open(trio/'predictions.csv.gz','rt') as src,gzip.open(dest/'predictions.csv.gz','wt',compresslevel=3) as dst:
        old=csv.DictReader(src)
        writer=csv.writer(dst)
        writer.writerow(['index','truth','Latin48_old','Latin48_ddd','Alnum64_old','Alnum64_ddd'])
        for k in range(1000):
            with (dest/'chunks'/f'{k}.csv').open() as f:chunk=list(csv.reader(f))
            assert len(chunk)==1000
            for j,(idx,w,*pred) in enumerate(chunk):
                prev=next(old)
                assert idx==prev['index']==str(k*1000+j) and w==prev['truth']
                words[w]+=1
                writer.writerow([idx,w,prev[names[0]],pred[0],prev[names[1]],pred[1]])
                for n,new,s in zip(names,pred,results):
                    p=prev[n]
                    s['old_ok']+=w==p
                    s['new_ok']+=w==new
                    s['changed']+=p!=new
                    s['fixed']+=p!=w==new
                    s['lost']+=p==w!=new
                    s['edits']+=distance(new,w)
                    s['short']+=len(new)<4
                    s['long']+=len(new)>4
                    s['case_ok']+=new.lower()==w
        assert next(old,None) is None
    assert (len(words),min(words.values()),max(words.values()))==(45691,5,44)
    rows=[dict(model=n,**s,old_accuracy=s['old_ok']/1e6,accuracy=s['new_ok']/1e6,
               delta_pp=(s['new_ok']-s['old_ok'])/1e4,cer=s['edits']/4e6) for n,s in zip(names,results)]
    save('accuracy.csv',rows)
    print(rows,flush=True)

class Timer:
    def __init__(self,s):
        self.s=s
    def run(self,names,inputs):
        self.shape=inputs['input1'].shape
        t=time.perf_counter_ns()
        result=self.s.run(names,inputs)
        self.dt=time.perf_counter_ns()-t
        return result

def bench():
    words=vocabulary('test')
    images=[sample(i,words)[1] for i in range(0,1000000,1000)]
    rows=[]
    for threads in (1,4):
        samples={n:[] for n in names}
        for r in range(3):
            for n in names[::1 if r%2==0 else -1]:
                ocr=reader(n,threads)
                timer=Timer(ocr._DdddOcr__ort_session)
                ocr._DdddOcr__ort_session=timer
                for j,im in enumerate(images[:50]+images):
                    t=time.perf_counter_ns()
                    word=ocr.classification(im)
                    end=time.perf_counter_ns()
                    if j>=50:samples[n].append((timer.dt,end-t))
                    if r==0 and j<10:
                        b=io.BytesIO()
                        im.save(b,format='PNG')
                        assert ocr.classification(b.getvalue())==word
                print(n,threads,timer.shape,flush=True)
                del ocr,timer
        for n in names:
            for opt,values in zip(['inference','with_pre_post'],np.array(samples[n]).T/1e6):
                rows.append(dict(model=n,threads=threads,scope=opt,n=len(values),mean_ms=values.mean(),p50_ms=np.median(values),p95_ms=np.percentile(values,95)))
        save('latency.csv',rows)

if __name__=='__main__':
    report()
    bench()
