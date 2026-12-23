"""Experiment F: train Query-40 with fresh regular and conditional samples."""
import argparse
from hard_log import HardLog
from rolling_metrics import RollingCounts
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from generate import ROOT
from hard_samples import HardSamples, F2Samples, KINDS
from tiny_models import build
from train_ocr import net
from train_tiny import student_input, export, atomic_save
from training_log import metrics_json


def arguments(f2=False):
    cli = argparse.ArgumentParser(description="F2 Query training" if f2 else __doc__)
    cli.add_argument('--out', type=Path, required=True)
    for flag in ('resume', 'distill', 'fast'):
        cli.add_argument('--'+flag, action='store_true')
    cli.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    for key, default in dict(steps=50000, batch=512, workers=8, seed=42, online_every=2000,
                             lr=.001, alpha=.5, temperature=3., hard_rate=.25).items():
        cli.add_argument('--'+key.replace('_','-'), type=type(default), default=default)
    cli.add_argument('--warmup', type=int)
    if f2:
        cli.add_argument('--model', choices=('xs','xx','nano','56','40'), default='nano',
                         help='Query size (xx selects query-xxs)')
        cli.set_defaults(steps=500000, batch=64, lr=.005)
    a = cli.parse_args()
    if f2:
        if a.hard_rate != .25:
            cli.error('F2 requires --hard-rate 0.25')
        if a.warmup is None:
            a.warmup = min(1000, a.steps//10)
        a.model = 'query-' + ('xxs' if a.model == 'xx' else a.model)
    if a.warmup is None:
        a.warmup = min(2000, a.steps//10)
    if (min(a.steps,a.batch,a.online_every)<1 or a.workers<0 or not 0<=a.warmup<a.steps
            or not 0<a.lr<math.inf or not 0<a.temperature<math.inf
            or not 0<=a.alpha<=1 or not 0<a.hard_rate<1):
        cli.error('Invalid training options')
    if a.fast and not (a.device.startswith('cuda') and torch.cuda.is_available()
                       and torch.cuda.is_bf16_supported()):
        cli.error('--fast requires BF16 CUDA')
    return a


def should_save_best(row, best, window, interval):
    if best is None:
        return True
    def score(metrics):
        return tuple(metrics[k] if metrics[k] is not None else -1 for k in ('exact','hard_exact'))
    return window == interval and score(row) >= score(best)


def main(f2=False):
    a = arguments(f2)
    experiment = 'F2' if f2 else 'F'
    model_name = a.model if f2 else 'query-nano'
    kinds = F2Samples.kinds if f2 else KINDS
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    data = (F2Samples if f2 else HardSamples)(a)
    period = len(data.schedules)
    slots = np.array([[kinds.index(k) for k in schedule] for schedule in data.schedules])
    normals = (slots == 0).sum(1).tolist()
    config = dict(vars(a), out=str(a.out), model=model_name, mix=dict(zip(kinds,data.counts)))
    if period > 1:
        config['mix'] = {k: float((slots == i).sum()) / period for i,k in enumerate(kinds)}
        config['mix_period'] = period
    config.pop('resume')
    folder = a.out
    path = folder/'checkpoint.pt'
    if a.resume:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError('Resume with identical training arguments')
    else:
        folder.mkdir(parents=True)
        state = dict(config=config, step=0, seconds=0., best=None, history=[])
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    fmt = torch.channels_last if a.fast else torch.contiguous_format
    model = build(model_name).to(device=a.device, memory_format=fmt)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4,
                            fused=True if a.fast else None)
    if a.resume:
        model.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        atomic_save(state['best_weights'],folder/'best.pt')
        (folder/'best.json').write_text(metrics_json(state['best'],pretty=True))
    teacher = None
    if a.distill:
        teacher = net('small')
        teacher.load_state_dict(torch.load(ROOT/'models/small_exp1220_0321/best.pt',
                                           map_location='cpu', weights_only=True))
        teacher.eval().requires_grad_(False).to(device=a.device,memory_format=fmt)
    batches = DataLoader(data, batch_size=a.batch, num_workers=a.workers,
                         sampler=range(state['step']*a.batch,len(data)),
                         pin_memory=a.device.startswith('cuda'))
    hard_log = HardLog(folder, a.seed, data.words, resume_bytes=state.get('hard_bytes'),
                       window=a.online_every, gate=state.get('hard_gate'))

    def source(index, slot):
        kind = data.kind_at(index)
        params = None if kind == 'normal' else data.params(index, kind)[:3]
        return index, kind, params

    log = folder/'progress.jsonl'
    log.write_text(''.join(metrics_json(r)+'\n' for r in state['history']))
    start = time.monotonic()-state['seconds']
    # Per-slot totals remain on the GPU until a reporting step.
    counts = torch.zeros((2,period,a.batch),dtype=torch.long,device=a.device)
    window = 0
    print(experiment, model_name,a.device,'after step',state['step'],flush=True)
    print('Batch average',config['mix'],flush=True)
    rolling = RollingCounts(a.online_every, 2, state.get('rolling'), a.device)
    recent = RollingCounts(100, 2, state.get('recent'), a.device)
    if a.resume and 'recent' not in state:
        # Recover the last available steps from older checkpoints' SMA ring.
        for i in range(max(0, rolling.seen-min(100, a.online_every)), rolling.seen):
            recent.add(rolling.rows[i % a.online_every])
    print(f'Accuracy: last {a.online_every} steps | Err / HardErr: last 100 steps', flush=True)
    for step,(gray,y,*red) in enumerate(batches,state['step']+1):
        phase = (step-a.warmup-1)/max(1,a.steps-a.warmup-1)
        lr = a.lr*(step/a.warmup if step<=a.warmup else .51+.49*math.cos(math.pi*phase))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        x = student_input(gray.to(a.device,non_blocking=True))
        y = y.to(a.device,non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.fast):
            logits = model(x).float()
            if teacher is not None:
                with torch.no_grad():
                    ref = teacher((red[0].to(a.device,non_blocking=True).float()-2)/253).float()
        ce = F.cross_entropy(logits.flatten(0,1),y.flatten())
        loss,kd = ce,None
        if teacher is not None:
            t = a.temperature
            kd = F.kl_div((logits/t).log_softmax(-1),(ref/t).softmax(-1),
                          reduction='sum')*(t*t/y.numel())
            loss = (1-a.alpha)*ce+a.alpha*kd
        wrong = logits.detach().argmax(-1)!=y
        misses = wrong.any(1)
        phase_index = (step-1) % period
        normal = normals[phase_index]
        step_errors = torch.stack((misses[:normal].sum(), misses[normal:].sum()))
        rolling.add(step_errors)
        recent.add(step_errors)
        counts[0,phase_index] += misses
        counts[1,phase_index] += wrong.sum(1)
        window += 1
        hard_log.record(step, logits, y, source=source, normal=slice(normal))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        report = step%a.online_every==0 or step==a.steps
        if not (report or step==1 or step%100==0):
            continue
        image,char = counts.cpu().numpy()
        row = dict(step=step,lr=lr,loss=loss.item(),ce=ce.item(),
                   kd=kd.item() if kd is not None else None,
                   seconds=round(time.monotonic()-start,2))
        def normal_count(length):
            cycles, tail = divmod(length, period)
            return cycles*sum(normals) + sum(normals[i % period] for i in range(step-tail, step))

        ordinary = normal_count(window)
        for prefix,mask,n in [('',slots==0,ordinary),('hard_',slots!=0,window*a.batch-ordinary)]:
            errors,chars = int(image[mask].sum()),int(char[mask].sum())
            row.update({prefix+'samples': n, prefix+'errors': errors, prefix+'char_errors': chars,
                        prefix+'exact': 1-errors/n if n else None,
                        prefix+'char_accuracy': 1-chars/(4*n) if n else None})
        if step==1 or step%1800==0:
            print('    Step    Normal      Hard   Err HardErr       Loss       LR',flush=True)
        sma_err, sma_hard_err = rolling.totals()
        err, hard_err = recent.totals()
        span = min(rolling.seen, a.online_every)
        n = normal_count(span)
        h = span*a.batch-n
        exact = f'{1-sma_err/n:9.4%}' if n else '      n/a'
        hard_exact = f'{1-sma_hard_err/h:9.4%}' if h else '      n/a'
        print(f"{experiment} {step:6} {exact} {hard_exact} "
              f"{err:5} {hard_err:7} {row['loss']:.4e} {lr:.2e}",flush=True)
        if not report:
            continue
        for i,kind in enumerate(kinds[1:], 1):
            row[kind+'_errors'] = int(image[slots == i].sum())
        if should_save_best(row, state['best'], window, a.online_every):
            state['best'] = row
            state['best_weights'] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            atomic_save(state['best_weights'],folder/'best.pt')
            (folder/'best.json').write_text(metrics_json(row,pretty=True))
        state['history'].append(row)
        state.update(step=step,rolling=rolling.state(),recent=recent.state(),hard_bytes=hard_log.offset(),hard_gate=hard_log.gate.state(),seconds=row['seconds'],weights=model.state_dict(),optimizer=opt.state_dict())
        atomic_save(state,path)
        atomic_save(state['weights'],folder/'last.pt')
        with log.open('a') as f:
            print(metrics_json(row),file=f)
        counts.zero_()
        window = 0
    export(folder)
    with (folder/'verify.log').open('w') as f:
        subprocess.run(['bash',str(ROOT.parents[1]/'verify_ctc.sh'),str(folder)],
                       stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    main()

"""
nohup bash train_f.sh \
    --fast \
    --distill \
    --alpha 0.5 \
    --temperature 3 \
    --steps 300000 \
    --batch 64 \
    --workers 8 \
    --lr 0.005 \
    --warmup 1000 \
    --online-every 2000 \
    --hard-rate 0.25 \
    --seed 1222 \
    --out outputs/glyphfit/models/hard/qn_b64_300k \
    > b64_300k.log 2>&1 &
"""