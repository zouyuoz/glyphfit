"""Paired rerun of both external ONNX models through ddddocr 1.5.6."""
import csv, gzip, hashlib, json, random, time, sys
from importlib.metadata import version
from multiprocessing import Pool
from unittest.mock import patch
import ddddocr
import numpy as np
import onnxruntime as ort
from generate import ROOT,generate
from split_ocr import vocabulary

trio=ROOT/'models/trio'
dest=trio/'ddddocr156'
names=('Latin48','Alnum64')
manifest=json.loads((trio/'manifest.json').read_text())
seed=manifest['seed']
labels=np.load(ROOT/'models/small_exp1220_0321/million/labels.npy')
assert version('ddddocr')=='1.5.6' and ort.__version__=='1.23.1'

def reader(name,threads):
    folder=trio/name
    # Only set intra-op parallelism, preserving the package's loader and classification().
    factory=ort.InferenceSession
    def session(path,**kwargs):
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads
        return factory(path,sess_options=options,**kwargs)
    with patch.object(ort,'InferenceSession',session):
        ocr=ddddocr.DdddOcr(import_onnx_path=str(folder/'model.onnx'),
                            charsets_path=str(folder/'charsets.json'),show_ad=False)
    assert ocr._DdddOcr__ort_session.get_providers()==['CPUExecutionProvider']
    return ocr

def init():
    global readers,words
    words=vocabulary('test')
    readers=[reader(name,1) for name in names]

def sample(i,words):
    rng=random.Random(f'{seed}/test/{i}')
    w=rng.choice(words)
    assert w==''.join(chr(97+int(c)) for c in labels[i])
    return w,generate(w,rng)[0]

def shard(k):
    rows=[]
    for i in range(k*1000,(k+1)*1000):
        w,im=sample(i,words)
        rows.append([i,w,*(r.classification(im) for r in readers)])
    tmp=dest/'chunks'/f'{k}.tmp'
    with tmp.open('w') as f:csv.writer(f).writerows(rows)
    tmp.replace(tmp.with_suffix('.csv'))
    return k

def main():
    (dest/'chunks').mkdir(exist_ok=True,parents=True)
    meta=dict(seed=seed,threads=1,versions={k:version(k) for k in ('ddddocr','onnxruntime','Pillow','numpy')})
    for name in names:
        meta[name]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (trio/name).glob('*') if p.is_file()}
        assert meta[name]['model.onnx']==manifest['models'][name]
    path=dest/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==meta
    path.write_text(json.dumps(meta,indent=2))
    tasks=[k for k in range(1000) if not (dest/'chunks'/f'{k}.csv').exists()]
    start=time.monotonic()
    with Pool(16,initializer=init) as pool:
        for j,k in enumerate(pool.imap_unordered(shard,tasks),1):
            if j==1 or j%50==0:print(j,len(tasks),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
