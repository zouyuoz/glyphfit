"""Paired Query-40 hard-example experiments B/C/D."""
import argparse
from hard_log import HardLog
from rolling_metrics import RollingCounts
import copy
import json
import math
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate
from generate import ROOT, generate, render, origins
from tiny_models import build
from train_ocr import net
from train_tiny import Samples, student_input, export, atomic_save
from training_log import metrics_json
from replay_log import ReplayTable


def replay_image(dataset, index, mutate, rng, params=None):
    if not mutate:
        return dataset[index]
    source = random.Random(f"tiny/{dataset.seed}/train/{index}")
    word = source.choice(dataset.words)
    _, meta = generate(word, source)
    pts, angles = meta["size_pt"], meta["clockwise_deg"]
    k = rng.randrange(4)
    angles[k] += rng.choice([d for d in (-1, 1) if abs(angles[k]+d) <= 10])
    pts[k] = rng.choice([p for p in meta["candidates_pt"] if abs(p-pts[k]) <= 1])
    values = [(d, p*4/3) for d, p in zip(angles, pts)]
    if params is not None:
        params[index] = (word, pts, angles)
    im = Image.fromarray(render(word, values, origins(word, values)))
    pair = (torch.from_numpy(np.array(im.convert("L")))[None],
            torch.tensor([ord(c)-97 for c in word]))
    return pair + (torch.from_numpy(np.array(im.getchannel(0)))[None],) if dataset.distill else pair


def fraction(acc):
    return .25 if acc >= .9999 else .15 if acc >= .999 else .05 if acc >= .99 else 0.


class Buffer:
    def __init__(self, arm, a):
        self.arm, self.a = arm, a
        self.items = []
        self.counts = Counter()
        self.rng = random.Random(a.seed)
        self.rate = a.replay_rate or 0.
        self.collecting = False

    def remove(self, i):
        self.counts[self.items[i][1]] -= 1
        self.items[i] = self.items[-1]
        self.items.pop()

    def add(self, index, group, near):
        if self.counts[group] >= max(1, self.a.capacity//4):
            return
        if len(self.items) >= self.a.capacity:
            self.remove(self.rng.randrange(len(self.items)))
        self.items.append([index, group, near, 0, 0])
        self.counts[group] += 1

    def draw(self, data):
        n = min(len(self.items), round(self.a.batch*self.rate))
        slots = self.rng.sample(range(len(self.items)), n)
        mutated = [self.arm != "B" and self.rng.random() < .75 for _ in slots]
        self.transforms = {}
        batch = [replay_image(data, self.items[i][0], m, self.rng, self.transforms)
                 for i, m in zip(slots, mutated)]
        return slots, mutated, default_collate(batch) if n else None

    @torch.no_grad()
    def observe(self, start, scores, y, slots, mutated, stats):
        n = len(slots)
        fresh = len(y)-n
        pred = scores.argmax(-1)
        wrong = pred != y
        bad = wrong[:fresh].any(1)
        stats["samples"] += fresh
        stats["errors"] += int(bad.sum())
        stats["char_errors"] += int(wrong[:fresh].sum())
        stats["mutated"] += sum(mutated)
        stats["exact_replays"] += n-sum(mutated)
        stats["near_replays"] += sum(self.items[i][2] for i in slots)
        retire = []
        for i, m, miss in zip(slots, mutated, wrong[fresh:].any(1).tolist()):
            item = self.items[i]
            item[3] += 1
            if not m:
                item[4] = 0 if miss else item[4]+1
            if item[3] >= self.a.max_uses or item[4] >= 5:
                retire.append(i)
        for i in sorted(retire, reverse=True):
            self.remove(i)
        # Unlock once, using only fresh samples in the current online window.
        if not self.collecting:
            if stats["errors"] * 100 > stats["samples"]:
                return
            self.collecting = True
        # Only new examples can enter the pool. Group by the most uncertain
        # position for near misses and the first wrong position otherwise.
        pos = wrong[:fresh].long().argmax(1)
        candidate = bad
        rival = pred[:fresh]
        if self.arm == "D":
            prob, ids = scores[:fresh].softmax(-1).topk(2, dim=-1)
            margin, weakest = (prob[:,:,0]-prob[:,:,1]).min(1)
            candidate = bad | (margin < self.a.margin)
            pos = torch.where(bad, pos, weakest)
            rival = torch.where(bad[:,None], rival, ids[:,:,1])
        idx = candidate.nonzero().flatten()
        j = pos[idx]
        for k, truth, guess, miss in torch.stack(
                (idx, y[idx,j], rival[idx,j], bad[idx].long()),1).tolist():
            self.add(start+k, min(truth,guess)*26+max(truth,guess), not miss)


def write_logs(folder, rec):
    (folder/'progress.jsonl').write_text(''.join(metrics_json(row)+'\n' for row in rec['progress']))
    if rec['best']:
        (folder/'best.json').write_text(metrics_json(rec['best'],pretty=True))
        atomic_save(rec['best_weights'],folder/'best.pt')
        atomic_save(rec['weights'],folder/'last.pt')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--distill',action='store_true')
    cli.add_argument('--fast',action='store_true')
    cli.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    for key, default in dict(steps=100000,batch=512,workers=8,seed=42,online_every=2000,
                            capacity=50000,max_uses=30).items():
        cli.add_argument('--'+key.replace('_','-'),type=int,default=default)
    cli.add_argument('--warmup',type=int)
    cli.add_argument('--lr',type=float,default=.001)
    cli.add_argument('--alpha',type=float,default=.5)
    cli.add_argument('--temperature',type=float,default=3.)
    cli.add_argument('--margin',type=float,default=.5,help='D: top two probability gap')
    cli.add_argument('--replay-rate',type=float,help='Override adaptive schedule with a fixed fraction')
    a=cli.parse_args()
    if a.warmup is None:
        a.warmup=min(2000,a.steps//10)
    if (min(a.steps,a.batch,a.online_every,a.capacity,a.max_uses)<1
            or a.workers<0 or not 0<=a.warmup<a.steps or not 0<=a.alpha<=1
            or not 0<=a.margin<=1 or not 0<a.lr<math.inf or not 0<a.temperature<math.inf
            or a.replay_rate is not None and not 0<=a.replay_rate<=.5):
        cli.error('Invalid settings; fixed replay rate must be 0 to 0.5')
    cuda=a.device.startswith('cuda')
    if a.fast and not (cuda and torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        cli.error('--fast requires BF16 CUDA')
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    fmt=torch.channels_last if a.fast else torch.contiguous_format
    config=dict(vars(a),model='query-40',out=str(a.out))
    config.pop('resume')
    ckpt=a.out/'checkpoint.pt'
    if a.resume:
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        if state['config']!=config:
            cli.error('Use the original arguments plus --resume')
    else:
        a.out.mkdir(parents=True)
        state=dict(config=config,step=0,seconds=0.,runs={})
    base=build('query-40')
    teacher=None
    if a.distill:
        teacher=net('small')
        teacher.load_state_dict(torch.load(ROOT/'models/small_exp1220_0321/best.pt',
                                           map_location='cpu',weights_only=True))
        teacher.eval().requires_grad_(False).to(device=a.device,memory_format=fmt)
    runs={}
    for arm in 'BCD':
        folder=a.out/arm
        folder.mkdir(exist_ok=True)
        (folder/'config.json').write_text(json.dumps(dict(config,arm=arm),indent=2))
        model=copy.deepcopy(base).to(device=a.device,memory_format=fmt)
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4,fused=True if a.fast else None)
        buf=Buffer(arm,a)
        rec=state['runs'].setdefault(arm,dict(progress=[],best=None,stats={}))
        if a.resume:
            model.load_state_dict(rec['weights'])
            opt.load_state_dict(rec['optimizer'])
            buf.items=rec['items']
            buf.counts=Counter(i[1] for i in buf.items)
            buf.rng.setstate(rec['rng'])
            buf.rate=rec['rate']
            buf.collecting=rec.get('collecting', False)
            if 'collecting' not in rec:
                buf.collecting=any(r['exact'] >= .99 for r in rec['progress'])
                if not buf.collecting:
                    buf.items=[]
                    buf.counts.clear()
        write_logs(folder,rec)
        runs[arm]=(folder,model,opt,buf,rec,Counter(rec['stats']))
    data=Samples('train',a.steps*a.batch,a.seed,a.distill)
    opts=dict(batch_size=a.batch,num_workers=a.workers,pin_memory=cuda)
    loader=DataLoader(data,sampler=range(state['step']*a.batch,len(data)),**opts)
    logs = {arm: HardLog(folder, a.seed, data.words, resume_bytes=rec.get('hard_bytes'),
                         margin=a.margin, window=a.online_every, gate=rec.get("hard_gate")) for arm,(folder,_,_,_,rec,_) in runs.items()}
    rolling = {arm: RollingCounts(a.online_every, 5, rec.get('rolling'))
               for arm,rec in state['runs'].items()}
    print(f'Accuracy, errors and replay: rolling {a.online_every} steps', flush=True)
    table=ReplayTable()
    start=time.monotonic()-state['seconds']
    print('Query-40 B/C/D',a.device,'starting after step',state['step'],flush=True)

    @torch.no_grad()
    def targets(red):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.fast):
            z=teacher((red.to(a.device).float()-2)/253)
        return (z.float()/a.temperature).softmax(-1)

    for step,(gray,label,*red) in enumerate(loader,state['step']+1):
        online=step%a.online_every==0 or step==a.steps
        phase=(step-a.warmup-1)/max(1,a.steps-a.warmup-1)
        lr=a.lr*(step/a.warmup if step<=a.warmup else .51+.49*math.cos(math.pi*phase))
        x0=student_input(gray.to(a.device,non_blocking=True))
        y0=label.to(a.device,non_blocking=True)
        soft0=targets(red[0]) if teacher is not None else None
        for arm,(folder,model,opt,buf,rec,stats) in runs.items():
            slots,mutated,replay=buf.draw(data)
            n=len(slots)
            x,y,soft=x0,y0,soft0
            if n:
                x=torch.cat((x0[:-n],student_input(replay[0].to(a.device))))
                y=torch.cat((y0[:-n],replay[1].to(a.device)))
                if teacher is not None:
                    soft=torch.cat((soft0[:-n],targets(replay[2])))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.fast):
                logits=model(x).float()
            ce=F.cross_entropy(logits.flatten(0,1),y.flatten())
            loss,kd=ce,None
            if teacher is not None:
                t=a.temperature
                kd=F.kl_div((logits/t).log_softmax(-1),soft,reduction='sum')*(t*t/y.numel())
                loss=(1-a.alpha)*ce+a.alpha*kd
            def source(index, slot):
                k = slot - (a.batch - n)
                if k < 0:
                    return index, 'normal', None
                origin = buf.items[slots[k]][0]
                return origin, 'mutation' if mutated[k] else 'replay', buf.transforms.get(origin)

            logs[arm].record(step, logits, y, source=source, normal=slice(a.batch-n))
            prev_errors, prev_chars = stats['errors'], stats['char_errors']
            buf.observe((step-1)*a.batch,logits.detach(),y,slots,mutated,stats)
            changes = sum(mutated)
            rolling[arm].add(torch.tensor([a.batch-n, stats['errors']-prev_errors,
                                           stats['char_errors']-prev_chars, n-changes, changes]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            if online or step%100==0 or step==1:
                total=stats['samples']
                row=dict(step=step,lr=lr,loss=loss.item(),ce=ce.item(),
                         kd=kd.item() if kd is not None else None,
                         **stats,exact=1-stats['errors']/total,
                         char_accuracy=1-stats['char_errors']/(4*total),pool=len(buf.items),
                         collecting=buf.collecting,target_rate=buf.rate,seconds=round(time.monotonic()-start,2))
                table.show(arm,rolling[arm].display(row))
            if online:
                # Compare complete windows only, except for short smoke runs.
                complete = step % a.online_every == 0
                best = rec['best']
                if best is None or (complete and row['exact'] >= best['exact']):
                    rec['best']=row
                    rec['best_weights']=copy.deepcopy(model.state_dict())
                    atomic_save(rec['best_weights'],folder/'best.pt')
                    (folder/'best.json').write_text(metrics_json(row,pretty=True))
                rec['progress'].append(row)
                with (folder/'progress.jsonl').open('a') as f:
                    print(metrics_json(row),file=f)
                if a.replay_rate is None:
                    buf.rate=fraction(row['exact'])
                stats.clear()
                rec.update(weights=model.state_dict(),optimizer=opt.state_dict(),items=buf.items,
                           hard_bytes=logs[arm].offset(),hard_gate=logs[arm].gate.state(),rolling=rolling[arm].state(),
                           rng=buf.rng.getstate(),rate=buf.rate,collecting=buf.collecting,stats=dict(stats))
                atomic_save(rec['weights'],folder/'last.pt')
        if online:
            state.update(step=step,seconds=time.monotonic()-start)
            atomic_save(state,ckpt)
    failures=[]
    for arm,(folder,*_) in runs.items():
        try:
            export(folder)
            with (folder/'verify.log').open('w') as log:
                subprocess.run(['bash',str(ROOT.parents[1]/'verify_ctc.sh'),str(folder)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        except Exception as exc:
            print(arm,exc,flush=True)
            failures.append(arm)
    if failures:
        raise RuntimeError(f'Export or validation failed for {failures}')


if __name__=='__main__':
    main()
