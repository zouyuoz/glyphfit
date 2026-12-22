"""CNN + CTC experiment, separate from the four-position classifiers."""

import argparse
from hard_log import HardLog
import json
from pathlib import Path
import random
import time

import numpy as np
import onnx
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from generate import ROOT, generate
from split_ocr import vocabulary
from training_log import metrics_json
from ctc_common import BLANK, CHARS, preprocess, decode


class Samples(Dataset):
    def __init__(self, split, count, config):
        self.words = vocabulary(split)
        self.split, self.count, self.config = split, count, config

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        a = self.config
        rng = random.Random(f"ctc/{a.seed}/{self.split}/{index}")
        word = rng.choice(self.words)
        im, _ = generate(word, rng)
        return torch.from_numpy(preprocess(im, a.width, a.height)), torch.tensor(
            [CHARS.index(c) for c in word]
        )


class CNNCTC(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        cin = 1
        for cout, pool in [(32, (2, 2)), (64, (2, 2)), (128, (2, 1)), (192, (2, 1))]:
            for _ in range(2):
                layers.extend(
                    [
                        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                        nn.BatchNorm2d(cout),
                        nn.ReLU(),
                    ]
                )
                cin = cout
            layers.append(nn.MaxPool2d(pool))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv1d(cin, cin, 3, padding=1), nn.ReLU(), nn.Conv1d(cin, len(CHARS), 1)
        )

    def forward(self, x):
        features = self.features(x).mean(dim=2)  # N,C,T
        return self.head(features).transpose(1, 2)  # N,T,27


class Deploy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).argmax(dim=2)  # int64 N,T


def loss_ctc(logits, targets):
    n, steps, _ = logits.size()
    # Four-character targets, no padding. Extra time steps separate adjacent repeats.
    required = targets.size(1) + (targets[:, 1:] == targets[:, :-1]).sum(1)
    if required.max().item() > steps:
        raise ValueError("CTC sequence too short for repeated letters")
    log_probs = logits.float().log_softmax(-1).transpose(0, 1).contiguous()
    return nn.functional.ctc_loss(
        log_probs,
        targets.to(logits.device),
        torch.full((n,), steps, dtype=torch.long),
        torch.full((n,), targets.size(1), dtype=torch.long),
        blank=BLANK,
        zero_infinity=False,
    )


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    hits = 0
    for x, y in loader:
        ids = model(x.to(device)).argmax(-1).cpu().tolist()
        for output, target in zip(ids, y.tolist()):
            hits += decode(output) == "".join(CHARS[i] for i in target)
    model.train()
    return hits / len(loader.dataset)


def export(folder):
    args = json.loads((folder / "config.json").read_text())
    w, h = args["width"], args["height"]
    model = CNNCTC()
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )
    wrapper = Deploy(model).eval()
    axes = {"input1": {0: "batch"}, "output": {0: "batch"}}
    if w == -1:
        axes["input1"][3] = "width"
        axes["output"][1] = "seq"
    x = torch.zeros(1, 1, h, w if w != -1 else int(120 * (h / 100)))
    path = folder / "custom.onnx"
    torch.onnx.export(
        wrapper,
        x,
        str(path),
        input_names=["input1"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes=axes,
        dynamo=False,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    assert not {"GRU", "LSTM", "RNN"} & {node.op_type for node in graph.graph.node}
    assert graph.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.INT64
    cfg = dict(charset=CHARS, image=[w, h], word=False, channel=1)
    (folder / "charsets.json").write_text(json.dumps(cfg, indent=2))
    # Cross-environment fixtures: real PNGs, reference preprocessing and PyTorch IDs.
    for i, word in enumerate(["baxo", "iima", "aaaa"]):
        image = generate(word, random.Random(111 + i))[0]
        if i == 2 and w == -1:
            image = image.resize((160, 100))
        image.save(folder / f"probe{i}.png")
        a = preprocess(image, w, h)[None]
        with torch.no_grad():
            logits = model(torch.from_numpy(a))
            ids = logits.argmax(2).numpy()
        np.savez(folder / f"probe{i}.npz", image=a, ids=ids, logits=logits.numpy())
    print("Exported", path, path.stat().st_size, "bytes")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=5)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--height", type=int, default=100)
    cli.add_argument(
        "--width", type=int, default=120, help="-1 for aspect-preserving dynamic width"
    )
    cli.add_argument("--val-size", type=int, default=128)
    cli.add_argument("--val-every", type=int, default=500)
    cli.add_argument(
        "--fast",
        action="store_true",
        help="Use CUDA BF16, channels-last CNN and fused AdamW",
    )
    cli.add_argument(
        "--log-every",
        type=int,
        default=1,
        help=argparse.SUPPRESS,
    )
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--export-only", type=Path, metavar="RUN_DIR")
    cli.add_argument("--init", type=Path, help="start a new run from CNNCTC weights")
    a = cli.parse_args()
    if a.export_only:
        return export(a.export_only)
    if (
        min(a.steps, a.batch, a.val_size, a.val_every, a.log_every) < 1
        or a.lr <= 0
        or a.workers < 0
    ):
        cli.error("Invalid training options")
    if (
        a.height < 16
        or (int(120 * (a.height / 100)) if a.width == -1 else a.width) < 28
    ):
        cli.error("Need H >= 16 and effective W >= 28 for 4 identical letters")
    if a.fast and (
        not a.device.startswith("cuda")
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        cli.error("--fast requires BF16-capable CUDA")
    folder = a.out or ROOT / "models" / "ctc" / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    model = CNNCTC().to(a.device)
    if a.fast:
        model.features.to(memory_format=torch.channels_last)
        print("Fast mode: BF16 CNN, channels-last, fused AdamW, FP32 CTC", flush=True)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    train = DataLoader(
        Samples("train", a.steps * a.batch, a),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=a.device.startswith("cuda"),
    )
    val = DataLoader(
        Samples("val", a.val_size, a),
        batch_size=a.batch,
        num_workers=a.workers,
        persistent_workers=a.workers > 0,
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=1e-4, fused=True if a.fast else None
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.steps, eta_min=a.lr * 0.02
    )
    print(
        folder,
        a.device,
        sum(p.numel() for p in model.parameters()),
        "parameters",
        flush=True,
    )
    hard_log = HardLog(folder, a.seed, train.dataset.words, prefix="ctc/")
    best = -1
    start = time.monotonic()
    for i, (x, y) in enumerate(train, 1):
        opt.zero_grad(set_to_none=True)
        inputs = x.to(a.device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=a.fast):
            logits = model(inputs)
        loss = loss_ctc(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite CTC loss")
        hard_log.record(i, logits, y, ctc=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        scheduler.step()
        validating = i % a.val_every == 0 or i == a.steps
        if i <= 5 or i % 100 == 0:
            print(i, f"{loss.item():.4e}", flush=True)
        if validating:
            score = validate(model, val, a.device)
            row = dict(
                step=i,
                loss=loss.item(),
                lr=lr,
                val_exact=score,
                seconds=round(time.monotonic() - start, 3),
            )
            with (folder / "progress.jsonl").open("a") as f:
                print(metrics_json(row), file=f, flush=True)
            print(metrics_json(row), flush=True)
            if score >= best:
                torch.save(model.state_dict(), folder / "best.pt")
                best = score
            torch.save(model.state_dict(), folder / "last.pt")
    export(folder)


if __name__ == "__main__":
    main()

"""
bash train_ctc.sh \
    --fast \
    --steps 100000 \
    --batch 256 \
    --workers 8 \
    --lr 0.001 \
    --height 100 \
    --width 120 \
    --val-size 10000 \
    --val-every 500 \
    --seed 42 \
    --out outputs/glyphfit/models/ctc/ctc100k
"""
