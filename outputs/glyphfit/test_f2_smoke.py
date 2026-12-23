"""Short CUDA smoke test in a temporary folder. No training artifacts are retained."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from hard_log import HardLog, reconstruct
from hard_samples import F2Samples, overlap
import train_f as train

def check(root):
    for batch in (1, 2, 3, 7, 16, 31, 32, 48, 64, 65, 128, 512):
        schedules = F2Samples.make_schedules(batch, .25)
        assert all(len(row)==batch for row in schedules)
        for k, n in zip(F2Samples.kinds, (48,5,3,2,2,2,2)):
            assert sum(row.count(k) for row in schedules)*64 == n*batch*len(schedules)
    for size in ('xs','xx','40','56','nano'):
        folder = root/size
        args = ['train_f2.py','--fast','--model',size,'--steps','2','--workers','0',
                '--online-every','1','--out',str(folder)]
        if size == '56':
            args.extend(['--batch','32','--distill'])
        with patch.object(sys,'argv',args):
            a = train.arguments(True)
            assert a.model == 'query-'+('xxs' if size=='xx' else size)
            if size not in ('56','nano'):
                data_batch = torch.randn(2,1,100,120,device='cuda')
                y = train.build(a.model).cuda()(data_batch)
                assert y.shape == (2,4,26)
                y.mean().backward()
                continue
            def save(state,path):
                train_save(state,path)
                if path.name=='checkpoint.pt' and state['step']==1:
                    raise InterruptedError()
            train_save=train.atomic_save
            with patch.object(train,'atomic_save',save):
                try:
                    train.main(True)
                except InterruptedError:
                    assert (folder/'checkpoint.pt').exists()
            args.append('--resume')
            train.main(True)
            if size == '56':
                assert train.F2Samples(a).kind_at(32+26) == 'il_j'
            assert [json.loads(s)['step'] for s in (folder/'progress.jsonl').read_text().splitlines()]==[1,2]
    a.distill=True
    data=F2Samples(a)
    for i in range(256):
        w,p,d,x=data.params(i*64+62,'mm')
        assert 'mm' in w and w in data.mm and overlap(w,p,d,x)<.30
    def source(i,j):
        kind=data.kind_at(i)
        return i,kind,None if kind=='normal' else data.params(i,kind)[:3]
    log=HardLog(root,a.seed,data.words)
    labels=torch.stack([data[i][1] for i in range(64)])
    logits=torch.zeros(64,4,26)
    log.record(1,logits,labels,source=source,normal=slice(48))
    assert not log.offset()
    log=HardLog(root,a.seed,data.words,window=1)
    logits.scatter_(2,labels.unsqueeze(-1),10.)
    logits[62:]=0
    logits[62,0,(labels[62,0]+1)%26]=10
    logits[63].scatter_(1,labels[63].unsqueeze(-1),.01)
    log.record(1,logits,labels,source=source,normal=slice(48))
    events=list(map(json.loads,log.path.read_text().splitlines()))
    assert [r['type'] for r in events]==['error','near_miss']
    for r in events:
        assert r['source']=='mm'
        assert (reconstruct(r)[:,:,0]==data[r['slot']][2].numpy()[0]).all()
    committed=log.offset()
    with log.path.open('a') as f:
        f.write('partial')
    resumed=HardLog(root,a.seed,data.words,resume_bytes=committed,gate=log.gate.state())
    assert resumed.gate.started==1 and resumed.offset()==committed
    print('PASS F2 models, resume, mm, gate, reconstruction and log recovery')

if __name__=='__main__':
    with TemporaryDirectory() as d:
        check(Path(d))
