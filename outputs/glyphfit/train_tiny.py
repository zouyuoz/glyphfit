"""Tiny four-position OCR with optional frozen Rice4 distillation."""
import argparse
from hard_log import HardLog
import csv
import subprocess
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ctc_common import CHARS, preprocess
from generate import ROOT, generate
from split_ocr import vocabulary
from training_log import metrics_json
from tiny_models import BASE_NAMES, NAMES, build
from train_ocr import net


class Samples(Dataset):
    def __init__(self, split, count, seed, distill=False):
        self.words = vocabulary(split)
        self.split, self.count, self.seed, self.distill = split, count, seed, distill

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        rng = random.Random(f"tiny/{self.seed}/{self.split}/{index}")
        word = rng.choice(self.words)
        image, _ = generate(word, rng)
        # Keep the loader's prefetched batches in uint8. Normalize on device.
        gray = torch.from_numpy(np.array(image.convert("L")))[None]
        label = torch.tensor([ord(c) - 97 for c in word])
        if self.distill:
            return gray, label, torch.from_numpy(np.array(image.getchannel(0)))[None]
        return gray, label


def student_input(gray):
    return (gray.float() / 255.0 - 0.456) / 0.224


def tiny_xs():
    return build("dense-xs")


class Deploy(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student
        self.register_buffer("positions", torch.tensor([0, 0, 1, 1, 2, 2, 3]))
        self.register_buffer("mask", torch.tensor([1, 0, 1, 0, 1, 0, 1]))

    def forward(self, x):
        ids = self.student(x).argmax(-1) + 1
        # Blank separators preserve repeated letters in ddddocr's CTC decoder.
        return ids.index_select(1, self.positions) * self.mask


@torch.no_grad()
def export(folder):
    config = json.loads((folder / "config.json").read_text())
    student = build(config.get("model", "dense-xs"))
    student.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    model = Deploy(student).eval()
    path = folder / "custom.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 100, 120), str(path),
                      input_names=["input1"], output_names=["output"], opset_version=17,
                      dynamic_axes={"input1": {0: "batch"}, "output": {0: "batch"}},
                      dynamo=False)
    onnx.checker.check_model(str(path))
    cfg = dict(charset=CHARS, image=[120, 100], word=False, channel=1)
    (folder / "charsets.json").write_text(json.dumps(cfg, indent=2))
    for i, word in enumerate(("baxo", "iima", "aaaa")):
        image = generate(word, random.Random(111 + i))[0]
        image.save(folder / f"probe{i}.png")
        x = torch.from_numpy(preprocess(image, 120, 100))[None]
        torch.testing.assert_close(x, student_input(torch.from_numpy(np.array(image.convert("L")))[None,None]))
        np.savez(folder / f"probe{i}.npz", image=x.numpy(), ids=model(x).numpy(),
                 logits=student(x).numpy())
    print("Exported", path, path.stat().st_size, "bytes")


@torch.no_grad()
def validate(model, batches):
    model.eval()
    hits = torch.cat([model(student_input(x)).argmax(-1) == y for x, y in batches])
    model.train()
    return hits.all(1).sum().item(), hits.sum().item()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", action="store_true", help="Train the original 12 models on shared batches")
    cli.add_argument("--models", nargs="+", choices=NAMES, help="Select models for shared batches")
    cli.add_argument("--resume", action="store_true", help="Resume the same --out and settings")
    cli.add_argument("--model", choices=NAMES, default="dense-xs")
    cli.add_argument("--distill", action="store_true", help="Enable frozen Rice4 teacher")
    cli.add_argument("--teacher", type=Path, default=ROOT / "models/small_exp1220_0321/best.pt")
    cli.add_argument("--alpha", type=float, default=0.5, help="Weight of temperature-scaled KL")
    cli.add_argument("--temperature", type=float, default=3.0)
    cli.add_argument("--steps", type=int, default=5)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--warmup", type=int, help="Default: min(2000, steps // 10)")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--val-size", type=int, default=128)
    cli.add_argument("--val-every", type=int, default=500)
    cli.add_argument("--log-every", type=int, default=1, help=argparse.SUPPRESS)
    cli.add_argument("--fast", action="store_true", help="CUDA BF16, channels-last and fused AdamW")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--export-only", type=Path, metavar="RUN_DIR")
    a = cli.parse_args()
    torch.set_num_threads(2)
    if a.export_only:
        return export(a.export_only)
    if a.warmup is None:
        a.warmup = min(2000, a.steps // 10)
    if (min(a.steps, a.batch, a.val_size, a.val_every, a.log_every) < 1
            or a.workers < 0 or not 0 <= a.warmup < a.steps or not 0 < a.lr < math.inf
            or not 0 <= a.alpha <= 1 or not 0 < a.temperature < math.inf):
        cli.error("Check counts, warmup < steps, lr > 0, alpha in [0,1], temperature > 0")
    cuda = a.device.startswith("cuda")
    if a.fast and not (cuda and torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        cli.error("--fast requires BF16-capable CUDA")
    torch.manual_seed(a.seed)
    fmt = torch.channels_last if a.fast else torch.contiguous_format
    teacher = None
    if a.distill:
        teacher = net("small")
        teacher.load_state_dict(torch.load(a.teacher, map_location="cpu", weights_only=True))
        teacher.eval().requires_grad_(False).to(device=a.device, memory_format=fmt)
    root = a.out or ROOT / "models/tiny" / time.strftime("%Y%m%d-%H%M%S")
    if a.models:
        if len(set(a.models)) != len(a.models):
            cli.error("Duplicate models")
        a.suite = True
    names = a.models or (BASE_NAMES if a.suite else [a.model])
    config = json.loads(json.dumps(vars(a), default=str))
    config.pop("resume")
    if not a.models:
        config.pop("models")
    checkpoint = root / "checkpoint.pt"
    if a.resume:
        if not a.out or not checkpoint.exists():
            cli.error("Resume needs --out with a completed validation checkpoint")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config or state["names"] != names:
            cli.error("Resume with the original options and --resume")
    else:
        root.mkdir(exist_ok=False, parents=True)
        state = dict(config=config, names=names, step=0, seconds=0., models={})
    runs = {}
    for name in names:
        folder = root / name if a.suite else root
        folder.mkdir(exist_ok=True)
        (folder / "config.json").write_text(json.dumps(dict(config, model=name), indent=2))
        model = build(name).to(device=a.device, memory_format=fmt)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4,
                                fused=True if a.fast else None)
        rec = state["models"].setdefault(name, dict(history=[], best=None))
        if a.resume:
            model.load_state_dict(rec["weights"])
            opt.load_state_dict(rec["optimizer"])
            write_history(folder, rec)
        runs[name] = (folder, model, opt, rec)
        print(folder, a.device, sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    print("Teacher:", a.teacher if a.distill else "off", "starting after step", state["step"], flush=True)
    opts = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=cuda)
    logs = {name: HardLog(folder, a.seed, vocabulary("train"), resume_bytes=rec.get("hard_bytes"),
                          gate=rec.get("hard_gate"))
            for name,(folder,_,_,rec) in runs.items()}
    offset = state["step"]
    train = DataLoader(Samples("train", a.steps * a.batch, a.seed, a.distill),
                       sampler=range(offset * a.batch, a.steps * a.batch), **opts)
    valid = []
    if offset < a.steps:
        val = DataLoader(Samples("val", a.val_size, a.seed), **opts)
        valid = [(x.to(a.device), y.to(a.device)) for x, y in val]
    start = time.monotonic() - state["seconds"]
    for step, (x, y, *red) in enumerate(train, offset + 1):
        if step <= a.warmup:
            lr = a.lr * step / a.warmup
        else:
            phase = (step - a.warmup - 1) / max(1, a.steps - a.warmup - 1)
            lr = a.lr * (0.51 + 0.49 * math.cos(math.pi * phase))
        x = student_input(x.to(a.device, non_blocking=True))
        y = y.to(a.device, non_blocking=True).flatten()
        if teacher is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.fast):
                rgb_r = red[0].to(a.device, non_blocking=True).float()
                ref = teacher((rgb_r - 2) / 253).float().flatten(0, 1)
            soft = F.softmax(ref / a.temperature, -1)
        validating = step % a.val_every == 0 or step == a.steps
        for name, (folder, model, opt, rec) in runs.items():
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.fast):
                logits = model(x).float().flatten(0, 1)
            ce = F.cross_entropy(logits, y)
            loss, kd = ce, None
            if teacher is not None:
                t = a.temperature
                kd = F.kl_div(F.log_softmax(logits / t, -1), soft, reduction="batchmean") * t**2
                loss = (1 - a.alpha) * ce + a.alpha * kd
            logs[name].record(step, logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            if step <= 5 or step % 100 == 0 or validating:
                row = dict(step=step, lr=lr, loss=loss.item(), ce=ce.item(),
                           kd=kd.item() if kd is not None else None)
                if validating:
                    correct, chars = validate(model, valid)
                    row.update(val_exact=correct / a.val_size, val_char=chars / (4*a.val_size),
                               val_errors=a.val_size - correct)
                    if rec["best"] is None or row["val_errors"] <= rec["best"]["val_errors"]:
                        rec["best"] = row
                        rec["best_weights"] = copy.deepcopy(model.state_dict())
                    rec["history"].append(row)
                    rec.update(weights=model.state_dict(), optimizer=opt.state_dict(), hard_bytes=logs[name].offset(),
                               hard_gate=logs[name].gate.state())
                row["seconds"] = round(time.monotonic() - start, 3)
                print(name, metrics_json(row), flush=True)
        if validating:
            state.update(step=step, seconds=time.monotonic() - start)
            atomic_save(state, checkpoint)
            for folder, model, opt, rec in runs.values():
                write_history(folder, rec, append=True)
            summary(root, runs)
    failures = []
    for name, (folder, _, _, _) in runs.items():
        try:
            export(folder)
            if a.suite:
                with (folder / "verify.log").open("w") as log:
                    subprocess.run(["bash", str(ROOT.parents[1] / "verify_ctc.sh"), str(folder)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        except Exception as exc:
            failures.append(name)
            print(name, "export/verify failed", exc, flush=True)
    summary(root, runs, failures)
    if failures:
        raise RuntimeError(f"Check exports and verify.log for {failures}")


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def write_history(folder, rec, append=False):
    # Rebuild from the last committed checkpoint after an interrupted write.
    with (folder / "progress.jsonl").open("a" if append else "w") as log:
        for row in rec["history"][-1:] if append else rec["history"]:
            print(metrics_json(row), file=log)
    (folder / "best.json").write_text(metrics_json(rec["best"], pretty=True))
    atomic_save(rec["best_weights"], folder / "best.pt")
    atomic_save(rec["weights"], folder / "last.pt")


def summary(root, runs, failures=None):
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "parameters", "step", "val_errors", "best_step",
                         "best_exact", "onnx_bytes", "status"])
        for name, (folder, model, _, rec) in runs.items():
            best, last = rec["best"], rec["history"][-1]
            path = folder / "custom.onnx"
            status = "training" if failures is None else ("failed" if name in failures else "done")
            writer.writerow([name, sum(p.numel() for p in model.parameters()), last["step"],
                             last["val_errors"], best["step"], best["val_exact"],
                             path.stat().st_size if path.exists() else "", status])


if __name__ == "__main__":
    main()
