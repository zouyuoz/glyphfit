"""Durable, per-model online OCR error history, independent of replay eligibility."""
from collections import deque
import json
import random
import shutil
import time

import torch
from ctc_common import decode
from generate import font_sizes, origins, render


def word(ids):
    return ''.join(chr(i+97) for i in ids)


def original(seed, index, words, prefix):
    rng = random.Random(f'{prefix}{seed}/train/{index}')
    w = rng.choice(words)
    sizes = font_sizes(w)
    return w, [rng.choice(sizes) for _ in w], [rng.randint(-10,10) for _ in w]


def reconstruct(row):
    """Return the original 120x100 RGB array, before model preprocessing."""
    v = [(d,p*4/3) for d,p in zip(row['clockwise_deg'],row['size_pt'])]
    return render(row['truth'],v,row['x'])


class AccuracyGate:
    """Unlock once using the sample-weighted rolling normal-string accuracy."""
    def __init__(self, window=2000, state=None):
        state = state or {}
        self.window = window
        self.started = state.get('started')
        self.history = deque(state.get('history', []))
        self.samples = sum(n for n, _ in self.history)
        self.errors = sum(e for _, e in self.history)

    def state(self):
        return dict(started=self.started, history=list(self.history))

    def update(self, step, samples, errors):
        if self.started is None:
            self.history.append((samples, errors))
            self.samples += samples
            self.errors += errors
            if len(self.history) > self.window:
                n, e = self.history.popleft()
                self.samples -= n
                self.errors -= e
            if self.samples and self.errors * 100 <= self.samples:
                self.started = step
                self.history.clear()
        return self.started is not None


class HardLog:
    def __init__(self, folder, seed, words, prefix='tiny/', resume_bytes=None, margin=.5,
                 window=2000, gate=None):
        self.gate = AccuracyGate(window, gate)
        self.seed, self.words, self.prefix, self.margin = seed, words, prefix, margin
        path = folder/'hard_examples.jsonl'
        if resume_bytes is not None:
            # A crash can leave a tail newer than the model checkpoint.
            if not path.exists() or path.stat().st_size < resume_bytes:
                raise RuntimeError(f'Missing checkpoint history: {path}')
            if path.stat().st_size > resume_bytes:
                with path.open('r+b') as f, path.with_suffix(f'.{time.time_ns()}.interrupted.jsonl').open('xb') as tail:
                    f.seek(resume_bytes)
                    shutil.copyfileobj(f,tail)
                    f.truncate(resume_bytes)
        self.path = path
        path.touch(exist_ok=True)

    def offset(self):
        return self.path.stat().st_size

    @torch.no_grad()
    def record(self, step, logits, labels, *, ctc=False, source=None, normal=slice(None)):
        """Log pre-update mistakes and correct low-margin examples from one batch."""
        y = labels.reshape(-1,4)
        scores = logits.detach().float().reshape(len(y),-1,27 if ctc else 26)
        pred = scores.argmax(-1)
        if self.gate.started is None:
            if ctc:
                errors = sum(decode(p) != word([v-1 for v in t])
                             for p, t in zip(pred.tolist(), y.tolist()))
                samples = len(y)
            else:
                ordinary = pred[normal]
                samples = len(ordinary)
                errors = int(ordinary.ne(y[normal].to(pred.device)).any(1).sum())
            if not self.gate.update(step, samples, errors):
                return
        prob = scores.softmax(-1)
        top = prob.topk(2,dim=-1).values
        gap = top[:,:,0]-top[:,:,1]
        conf = top[:,:,0]
        if ctc:
            # Measure uncertainty at emitted tokens, ignoring blank and repeats.
            keep = pred.ne(0)
            keep[:,1:] &= pred[:,1:] != pred[:,:-1]
            gap = gap.masked_fill(~keep,1)
            conf = conf.masked_fill(~keep,1)
            conf[~keep.any(1)] = 0
            ids = range(len(y))
        else:
            bad = pred.ne(y.to(pred.device)).any(1)
            ids = (bad | (gap < self.margin).any(1)).nonzero().flatten()
            if ids.numel()==0:
                return
        measures = torch.stack((conf.amin(1),gap.amin(1)),1)[ids].tolist()
        truth = y[ids].tolist()
        outputs = pred[ids].tolist()
        lines = []
        for j,t,p,(confidence,margin) in zip(list(ids) if ctc else ids.tolist(),truth,outputs,measures):
            actual = decode(p) if ctc else word(p)
            expected = word([c-1 for c in t] if ctc else t)
            if actual==expected and margin>=self.margin:
                continue
            index = (step-1)*len(y)+j
            kind, params = 'normal', None
            if source is not None:
                index,kind,params = source(index,j)
            w,pts,deg = params if params is not None else original(self.seed,index,self.words,self.prefix)
            if w!=expected:
                raise ValueError(f'Hard-example label mismatch at {index}: {w} vs {expected}')
            xs = origins(w,[(d,s*4/3) for d,s in zip(deg,pts)])
            entry = dict(step=step,slot=j,seed=self.seed,sample_index=index,source=kind,
                         truth=w,prediction=actual,type='error' if actual!=w else 'near_miss',
                         confidence=round(confidence,7),margin=round(margin,7),
                         size_pt=pts,clockwise_deg=deg,x=xs)
            lines.append(json.dumps(entry,separators=(',',':'))+'\n')
        if lines:
            with self.path.open('a',encoding='utf8') as f:
                f.writelines(lines)
