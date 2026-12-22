"""Regression checks for the persistent training error archive."""
import json

from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
from hard_log import AccuracyGate, HardLog, reconstruct
from train_tiny import Samples
from train_replay import Buffer
from hard_samples import HardSamples
from focus import Mixed
from train_ctc import Samples as CTC
from ctc_common import preprocess


def check(folder):
    opts=SimpleNamespace(seed=42,batch=32,steps=2,distill=True,hard_rate=.25,
                         replay_rate=.25,capacity=200,max_uses=30,width=120,height=100)
    data=Samples('train',64,42,True)
    log=HardLog(folder,42,data.words)
    images,y,red=torch.utils.data.default_collate([data[i] for i in range(32)])
    scores=torch.zeros(32,4,26)
    scores.scatter_(2,y.unsqueeze(-1),10.)
    scores[0,0,(y[0,0]+1)%26]=11
    scores[1,2,(y[1,2]+1)%26]=9.8
    log.record(1,scores,y)
    assert log.offset()==0
    log=HardLog(folder,42,data.words)
    log.record(1,scores,y,normal=slice(2,None))
    assert log.gate.started==1
    offset=log.offset()
    rows=[json.loads(l) for l in log.path.read_text().splitlines()]
    assert [r['type'] for r in rows]==['error','near_miss']
    for j,r in enumerate(rows):
        assert np.array_equal(reconstruct(r)[:,:,0],red[j,0].numpy())
    log.record(1,scores,y)
    log=HardLog(folder,42,data.words,resume_bytes=offset,gate=log.gate.state())
    assert log.offset()==offset
    assert len(list(folder.glob('*.interrupted.jsonl')))==1
    buf=Buffer('D',opts)
    for i in range(16):
        buf.add(i,i,False)
    slots,muts,replay=buf.draw(data)
    def source(i,j):
        idx=buf.items[slots[j]][0]
        return idx, 'mutation' if muts[j] else 'replay', buf.transforms.get(idx)
    log.record(2,scores[:8]*0,replay[1],source=source)
    for j,r in enumerate(log.path.read_text().splitlines()[-8:]):
        assert np.array_equal(reconstruct(json.loads(r))[:,:,0],replay[2][j,0].numpy())
    for ds in [HardSamples(opts),Mixed(32,True)]:
        def src(i,j):
            if isinstance(ds,Mixed):
                return ds.source(i,j)
            kind=ds.schedule[j]
            return i,kind,None if kind=='normal' else ds.params(i,kind)[:3]
        log=HardLog(folder,ds.seed,ds.words,prefix='' if isinstance(ds,Mixed) else 'tiny/',gate={'started':1})
        rows=[ds[i] for i in range(32)]
        log.record(1,scores*0,torch.stack([r[1] for r in rows]),source=src)
        for r,img in zip(log.path.read_text().splitlines()[-32:],rows):
            assert np.array_equal(reconstruct(json.loads(r))[:,:,0],img[0 if len(img)==2 else 2][0].numpy())
    ds=CTC('train',8,opts)
    x,y=torch.utils.data.default_collate([ds[i] for i in range(8)])
    log=HardLog(folder,42,ds.words,prefix='ctc/')
    log.record(1,torch.zeros(8,30,27),y,ctc=True)
    assert log.gate.started is None
    log.gate.update(2,1000,0)
    log.record(1,torch.zeros(8,30,27),y,ctc=True)
    for i,line in enumerate(log.path.read_text().splitlines()[-8:]):
        r=json.loads(line)
        assert r['prediction']==''
        np.testing.assert_array_equal(preprocess(Image.fromarray(reconstruct(r)),120,100),x[i].numpy())


if __name__=='__main__':
    gate = AccuracyGate(2)
    assert not gate.update(1, 100, 80)
    assert not gate.update(2, 80, 1)
    gate = AccuracyGate(2, gate.state())
    assert gate.update(3, 20, 0) and gate.started == 3
    assert gate.update(4, 100, 100)
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
    print('PASS: original, near miss, resume, mutation, focus, F, CTC')
