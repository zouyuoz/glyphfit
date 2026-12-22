"""Fresh, conditional training draws. No stored test examples or replay."""
import random
from functools import lru_cache

import numpy as np
from PIL import Image
import torch

from generate import font_sizes, origins, render
from train_tiny import Samples

KINDS = ('normal', 'overlap', 'il_j', 'angle', 'size', 'other')
# Use a padded row stride so shifting a glyph never spills into the next row.
CLIP = int.from_bytes((b'\xff'*15 + b'\0'*17)*100, 'little')


@lru_cache(maxsize=16384)
def ink(c, pt, angle):
    a = render(c, [(angle, pt*4/3)], [32])[:, :, 0] >= 129
    packed = np.packbits(a, axis=1, bitorder='little')
    return int.from_bytes(np.pad(packed, ((0, 0), (0, 17))).tobytes(), 'little')


def overlap(word, pts, angles, xs):
    masks = [((ink(c, p, d) << x) >> 32) & CLIP
             for c, p, d, x in zip(word, pts, angles, xs)]
    return max((u & v).bit_count() / max(1, min(u.bit_count(), v.bit_count()))
               for u, v in zip(masks, masks[1:]))


def quotas(batch, rate):
    hard = round(batch * rate)
    if not 0 < hard < batch:
        raise ValueError('Batch must contain both regular and hard samples')
    # Largest remainder allocation for the 8:5:4:3:5 mix.
    q = [hard*w/25 for w in (8, 5, 4, 3, 5)]
    counts = list(map(int, q))
    for i in sorted(range(5), key=lambda i: q[i]-counts[i], reverse=True)[:hard-sum(counts)]:
        counts[i] += 1
    return [batch-hard, *counts]


class HardSamples(Samples):
    def __init__(self, args):
        super().__init__('train', args.batch*args.steps, args.seed, args.distill)
        self.counts = quotas(args.batch, args.hard_rate)
        self.schedule = [k for k, n in zip(KINDS, self.counts) for _ in range(n)]
        self.il_j = [w for w in self.words if 'j' in w and any(c in 'il' for c in w[1:3])]
        self.other = [w for w in self.words if 'i' not in w and 'l' not in w
                      and any(c in 'nahdfjt' for c in w[1:3])]

    def params(self, index, kind):
        rng = random.Random(f'F/{self.seed}/{index}')
        pool = self.il_j if kind == 'il_j' else self.other if kind == 'other' else self.words
        for _ in range(1000):
            word = rng.choice(pool)
            choices = font_sizes(word)
            pts = [rng.choice(choices) for _ in word]
            angles = [rng.randint(-10, 10) for _ in word]
            k = rng.randrange(3)
            if kind == 'size':
                if max(choices)-min(choices) < 9:
                    continue
                i, j = rng.sample(range(4), 2)
                pts[i], pts[j] = min(choices), max(choices)
            elif kind == 'angle':
                left = rng.randint(8, 10)
                right = rng.randint(-10, left-18)
                angles[k:k+2] = rng.choice(([left,right], [right,left]))
            else:
                # Bias the proposal toward converging strokes, then check actual ink.
                if kind == 'il_j' and rng.random() < .75:
                    k = rng.choice([j for j in (0, 1) if word[j+1] in 'il'])
                angles[k:k+2] = [rng.randint(6,10), rng.randint(-10,-5)]
            values = [(d, p*4/3) for d, p in zip(angles, pts)]
            xs = origins(word, values)
            if kind in ('overlap', 'il_j', 'other'):
                limit = {'overlap': .30, 'il_j': .40, 'other': .20}[kind]
                if overlap(word, pts, angles, xs) < limit:
                    continue
            return word, pts, angles, xs
        raise RuntimeError(f'No eligible draw for {kind} at index {index}')

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        kind = self.schedule[index % len(self.schedule)]
        if kind == 'normal':
            return super().__getitem__(index)
        word, pts, angles, xs = self.params(index, kind)
        image = Image.fromarray(render(word, [(d,p*4/3) for d,p in zip(angles,pts)], xs))
        pair = (torch.from_numpy(np.array(image.convert('L')))[None],
                torch.tensor([ord(c)-97 for c in word]))
        if self.distill:
            return *pair, torch.from_numpy(np.array(image.getchannel(0)))[None]
        return pair


class F2Samples(HardSamples):
    kinds = (*KINDS, 'mm')

    def __init__(self, args):
        super().__init__(args)
        if args.batch != 64 or args.hard_rate != .25:
            raise ValueError('F2 uses batch 64 and hard rate 0.25')
        self.counts = [48, 5, 3, 2, 2, 2, 2]
        self.schedule = [k for k, n in zip(self.kinds, self.counts) for _ in range(n)]
        self.mm = [w for w in self.words if 'mm' in w]

    def params(self, index, kind):
        if kind != 'mm':
            return super().params(index, kind)
        rng = random.Random(f'F2/mm/{self.seed}/{index}')
        for _ in range(1000):
            word = rng.choice(self.mm)
            choices = font_sizes(word)
            pts = [rng.choice(choices) for _ in word]
            angles = [rng.randint(-10, 10) for _ in word]
            xs = origins(word, [(d, p*4/3) for d, p in zip(angles, pts)])
            if overlap(word, pts, angles, xs) < .30:
                return word, pts, angles, xs
        raise RuntimeError(f'No eligible mm draw for index {index}')
