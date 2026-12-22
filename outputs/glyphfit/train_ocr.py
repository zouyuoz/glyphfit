import argparse
from hard_log import HardLog
import json
import time
from pathlib import Path

import torch as t
from torch import nn
from torch.utils.data import DataLoader

from generate import ROOT
from split_ocr import vocabulary
from training_log import metrics_json


class Data(t.utils.data.Dataset):
    def __init__(self, size, group, seed=42):
        self.size, self.seed = size, seed
        self.group = group
        self.words = vocabulary(group)

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if not 0 <= i < self.size:
            raise IndexError(i)
        import random

        from generate import generate

        rng = random.Random(f"{self.seed}/{self.group}/{i}")
        word = rng.choice(self.words)
        im, _ = generate(word, rng)
        return t.frombuffer(bytearray(im.getchannel(0).tobytes()), dtype=t.uint8).view(
            1, 100, 120
        ), t.tensor([ord(c) - 97 for c in word])


def net(name):
    layers = []
    c = 1
    for i, k in enumerate(
        {"small": [32, 64, 128, 192], "medium": [48, 96, 192, 288]}[name]
    ):
        for stride in (2 if i < 3 else (2, 1), 1):
            layers.extend(
                [
                    nn.Conv2d(c, k, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(k),
                    nn.ReLU(),
                ]
            )
            c = k
    layers.extend(
        [
            nn.AvgPool2d((7, 1)),
            nn.Flatten(),
            nn.Linear(c * 15, 104),
            nn.Unflatten(1, (4, 26)),
        ]
    )
    return nn.Sequential(*layers)


def load(x):
    return ((x.cuda(non_blocking=True).float() - 2) / 253).contiguous(
        memory_format=t.channels_last
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=["small", "medium"])
    cli.add_argument("--steps", type=int, default=1600)
    cli.add_argument("--batch", type=int, default=256)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--tag", default="")
    a = cli.parse_args()
    path = ROOT / "models" / (a.name + a.tag)
    path.mkdir(exist_ok=False)
    t.manual_seed(42)
    train = Data(a.steps * a.batch, "train", 43 if a.resume else 42)
    val = Data(10000, "val")
    (path / "config.json").write_text(
        json.dumps(
            dict(
                vars(a),
                excluded=sorted(
                    p.name for p in (ROOT / "targets").iterdir() if p.is_dir()
                ),
            ),
            default=str,
        )
    )
    loader = DataLoader(
        train, batch_size=a.batch, num_workers=a.workers, pin_memory=True
    )
    model = net(a.name).cuda().to(memory_format=t.channels_last)
    if a.resume:
        model.load_state_dict(t.load(a.resume, map_location="cpu", weights_only=True))
    opt = t.optim.AdamW(model.parameters(), weight_decay=0.0001, fused=True)
    sched = t.optim.lr_scheduler.OneCycleLR(
        opt, 0.001 if a.resume else 0.003, total_steps=a.steps, pct_start=0.08
    )
    print(sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    valid = [
        (load(x), y.cuda()) for x, y in DataLoader(val, batch_size=256, num_workers=4)
    ]
    hard_log = HardLog(path, train.seed, train.words, prefix="")
    best = -1
    start = time.monotonic()
    for step, (x, y) in enumerate(loader, 1):
        x = load(x)
        y = y.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with t.autocast("cuda", dtype=t.bfloat16):
            out = model(x)
            loss = nn.functional.cross_entropy(out.flatten(0, 1), y.flatten())
        hard_log.record(step, out, y)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == a.steps or step == 20:
            model.eval()
            with t.no_grad():
                ok = t.cat([model(u).argmax(2) == v for u, v in valid])
                score = ok.all(1).float().mean().item()
                row = dict(
                    step=step,
                    loss=loss.item(),
                    val_char=ok.float().mean().item(),
                    val_exact=score,
                    seconds=round(time.monotonic() - start, 2),
                )
                print(metrics_json(row), flush=True)
                with open(path / "progress.jsonl", "a") as f:
                    print(metrics_json(row), file=f)
                if score >= best:
                    best = score
                    t.save(model.state_dict(), path / "best.pt")
            model.train()


if __name__ == "__main__":
    main()
