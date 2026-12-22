"""Matched fine-tuning experiment. Train vocabulary only for mining."""

from hard_log import HardLog
import random, json, sys, time
import numpy as np
from train_ocr import ROOT, Data, net, t, load, DataLoader, nn
from generate import generate, font_sizes
from gd_spacing import render, origins

base = ROOT / "models"
out = base / "focus"
out.mkdir(exist_ok=True)


def overlap(w, j, v, x):
    def mask(ids):
        return (
            render(
                "".join(w[k] for k in ids), [v[k] for k in ids], [x[k] for k in ids]
            )[:, :, 0]
            > 128
        )

    a = mask([j])
    return float((a & mask([k for k in range(4) if k != j])).sum() / max(1, a.sum()))


def values(d):
    return list(zip(d["clockwise_deg"], [p * 4 / 3 for p in d["size_pt"]]))


def start():
    model = net("small")
    model.load_state_dict(
        t.load(base / "small_extended/best.pt", map_location="cpu", weights_only=True)
    )
    return model.cuda().to(memory_format=t.channels_last)


@t.no_grad()
def mine():
    data = Data(307200, "train", seed=710)
    model = start().eval()
    margins = []
    for x, y in DataLoader(data, batch_size=256, num_workers=8, pin_memory=True):
        z = model(load(x))
        label = y.cuda().unsqueeze(2)
        true = z.gather(2, label).squeeze(2)
        z.scatter_(2, label, -1e6)
        alt, which = z.max(2)
        skip = ((label.squeeze(2) == 8) & (which == 11)) | (
            (label.squeeze(2) == 11) & (which == 8)
        )
        margins.append((true - alt).masked_fill(skip, 1e6).min(1))
    score = t.cat([u.values for u in margins]).cpu().numpy()
    pos = t.cat([u.indices for u in margins]).cpu().numpy()
    hard = []
    for i in np.argsort(score):
        rng = random.Random(f"710/train/{i}")
        w = rng.choice(data.words)
        _, d = generate(w, rng)
        j = int(pos[i])
        ratio = overlap(w, j, values(d), d["x"])
        if ratio < 0.30:
            hard.append(
                [w, j, d["size_pt"], d["clockwise_deg"], ratio, float(score[i])]
            )
        if len(hard) == 4096:
            break
    (out / "hard.json").write_text(json.dumps(hard))
    print(len(hard), sum(r[-1] < 0 for r in hard), flush=True)


if __name__ == "__main__" and sys.argv[1] == "mine":
    mine()


class Mixed(Data):
    def __init__(self, count, mix):
        super().__init__(count, "train", seed=711)
        self.hard = json.loads((out / "hard.json").read_text()) if mix else None

    def __getitem__(self, i):
        if not self.hard or i % 8:
            return super().__getitem__(i)
        w, v, x = self.transform(i)
        red = render(w, v, x)[:, :, 0].copy()
        return t.from_numpy(red)[None], t.tensor([ord(c) - 97 for c in w])

    def source(self, i, slot):
        if not self.hard or i % 8:
            return i, 'normal', None
        w, v, _ = self.transform(i)
        return i, 'focus', (w, [round(em*.75) for _,em in v], [a for a,_ in v])

    def transform(self, i):
        rng = random.Random(f"focus/{i}")
        w, j, pts, deg, _, _ = rng.choice(self.hard)
        candidates = font_sizes(w)
        for _ in range(4):
            v = [
                (
                    max(-10, min(10, a + rng.randint(-2, 2))),
                    (s if k == j or rng.random() < 0.65 else rng.choice(candidates))
                    * 4
                    / 3,
                )
                for k, (s, a) in enumerate(zip(pts, deg))
            ]
            x = origins(w, v)
            if overlap(w, j, v, x) < 0.30:
                break
        else:
            v = list(zip(deg, [s * 4 / 3 for s in pts]))
            x = origins(w, v)
        return w, v, x


def fit(mode):
    from export_ocr import export

    t.manual_seed(712)
    path = base / ("small_" + mode)
    path.mkdir()
    steps = 2400
    train = Mixed(steps * 256, mode == "mixed")
    loader = DataLoader(train, batch_size=256, num_workers=9, pin_memory=True)
    model = start()
    opt = t.optim.AdamW(model.parameters(), weight_decay=0.0001, fused=True)
    sched = t.optim.lr_scheduler.OneCycleLR(
        opt, 0.00035, total_steps=steps, pct_start=0.08
    )
    val = [
        (load(x), y.cuda())
        for x, y in DataLoader(Data(10000, "val"), batch_size=256, num_workers=4)
    ]
    hard_log = HardLog(path, train.seed, train.words, prefix="")
    tick = time.monotonic()
    for i, (x, y) in enumerate(loader, 1):
        opt.zero_grad(set_to_none=True)
        with t.autocast("cuda", dtype=t.bfloat16):
            logits = model(load(x))
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1), y.cuda().flatten()
            )
        hard_log.record(i, logits, y, source=train.source,
                        normal=[j for j in range(len(y)) if j % 8] if train.hard else slice(None))
        loss.backward()
        opt.step()
        sched.step()
        if i % 400 == 0:
            model.eval()
            with t.no_grad():
                err = sum(int((model(x).argmax(-1) != y).any(1).sum()) for x, y in val)
            print(mode, i, err, round(time.monotonic() - tick, 1), flush=True)
            model.train()
    t.save(model.state_dict(), path / "best.pt")
    export(path)


if __name__ == "__main__" and sys.argv[1] in ("control", "mixed"):
    fit(sys.argv[1])
