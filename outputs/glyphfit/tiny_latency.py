"""Run after benchmark_tiny.py on the same Linux host."""
import os
import time
import csv
import numpy as np
from benchmark_tiny import dest, root, names, sample, session, save

os.sched_setaffinity(0, {5,6,7,8})
a = np.load(dest/'ids.npy', mmap_mode='r')
rows = list(csv.DictReader((dest/'accuracy.csv').open()))
inputs = [{'input1':sample(i)[0][None]} for i in range(512)]
for threads in (1,4):
    for k,(name,row) in enumerate(zip(names,rows),1):
        os.sched_setaffinity(0,{5} if threads==1 else {5,6,7,8})
        s = session(name,threads)
        for i in range(100):
            s.run(None,inputs[i])
        times=[]
        out=[]
        for i in range(3000):
            feed=inputs[i%512]
            start=time.perf_counter_ns()
            ans=s.run(None,feed)
            elapsed=time.perf_counter_ns()-start
            times.append(elapsed/1e6)
            if i<512:
                out.append(ans[0][0,::2])
        row[f'p50_{threads}t_ms'],row[f'p95_{threads}t_ms']=np.percentile(times,[50,95]).round(6)
        row[f'diff_{threads}t']=int((np.array(out)!=a[k,:512]).any(1).sum())
        print(name,threads,row[f'p50_{threads}t_ms'],row[f'diff_{threads}t'],flush=True)
        del s
    save('results.csv',rows)
