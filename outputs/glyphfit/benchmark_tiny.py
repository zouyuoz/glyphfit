"""Run with work/ctc311/bin/python. Fixed, paired test on exported Tiny graphs."""
import csv, json, random, time, hashlib, multiprocessing as mp
import numpy as np
import onnxruntime as ort
from generate import ROOT, generate
from split_ocr import vocabulary
from ctc_common import preprocess

root = ROOT / 'models/tiny/overnight01'
dest = root / 'million_728613059'
names = [r['model'] for r in csv.DictReader((root/'summary.csv').open())]
seed, count, batch = 728613059, 1000000, 64
words = vocabulary('test')


def session(name, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(root/name/'custom.onnx'), opts, providers=['CPUExecutionProvider'])


def sample(i):
    rng = random.Random(f'tiny-eval/{seed}/{i}')
    word = rng.choice(words)
    return preprocess(generate(word, rng)[0],120,100), [ord(c)-96 for c in word]


def init():
    global sessions
    sessions = [session(n) for n in names]


def run(start):
    x, y = zip(*(sample(i) for i in range(start,min(start+batch,count))))
    feed = {'input1':np.stack(x)}
    results = [np.array(y)]
    for s in sessions:
        ids = s.run(None,feed)[0]
        assert ids.shape == (len(x),7) and not ids[:,1::2].any()
        results.append(ids[:,::2])
    return start,np.array(results,dtype=np.uint8)


def save(file,rows):
    with (dest/file).open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def accuracy():
    dest.mkdir()
    assert len(words)==45691 and len(names)==12
    (dest/'manifest.json').write_text(json.dumps(dict(seed=seed,count=count,words=len(words),
        batch=batch,ort=ort.__version__,sha256={n:hashlib.sha256((root/n/'custom.onnx').read_bytes()).hexdigest() for n in names}),indent=2))
    a = np.zeros((13,count,4),np.uint8)
    start = time.monotonic()
    with mp.get_context('fork').Pool(18,initializer=init) as pool:
        for j,(i,r) in enumerate(pool.imap_unordered(run,range(0,count,batch)),1):
            a[:,i:i+r.shape[1]]=r
            if j%500==0 or j==10:
                print(j*batch,round(time.monotonic()-start,2),flush=True)
    assert a.min()>0 and a.max()<=26
    np.save(dest/'ids.npy',a)
    _,freq=np.unique(a[0],axis=0,return_counts=True)
    print('coverage',len(freq),freq.min(),freq.max())
    rows=[]
    for name,p in zip(names,a[1:]):
        bad = p!=a[0]
        errors=int(bad.any(1).sum())
        rows.append(dict(model=name,errors=errors,exact=1-errors/count,char_errors=int(bad.sum()),bytes=(root/name/'custom.onnx').stat().st_size))
    save('accuracy.csv',rows)


if __name__=='__main__':
    accuracy()
