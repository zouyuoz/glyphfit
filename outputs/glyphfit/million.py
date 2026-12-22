"""Reproducible paired evaluation for the 1.2M step checkpoint."""

import csv, json, sys, time, hashlib
from pathlib import Path
import numpy as np
from generate import ROOT
from split_ocr import vocabulary

model = ROOT / "models/small_exp1220_0321"
dest = model / "million"
cache = ROOT.parents[1] / "work" / "million_0321"
N = 1_000_000
seed = 204126701
paths = {
    "fp32": model / "model.onnx",
    "int8": model / "int8.onnx",
    "mixed": ROOT / "models/focus/mixed.onnx",
}


def first():
    import torch as t
    from train_ocr import Data, net, DataLoader, load

    dest.mkdir()
    cache.mkdir()
    data = Data(N, "test", seed)
    train, val = [set(vocabulary(g)) for g in ("train", "val")]
    assert set(json.loads((model / "config.json").read_text())["excluded"]) == {
        p.name for p in (ROOT / "targets").iterdir() if p.is_dir()
    }
    assert not set(data.words) & (train | val)
    assert len(data.words) == 45691
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                count=N,
                words=len(data.words),
                checkpoint=hashlib.sha256((model / "best.pt").read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )
    image = np.memmap(
        cache / "red.bin", dtype="uint8", mode="w+", shape=(N, 1, 100, 120)
    )
    y = np.empty((N, 4), dtype=np.uint8)
    pred = np.empty_like(y)
    m = net("small")
    m.load_state_dict(t.load(model / "best.pt", map_location="cpu", weights_only=True))
    m.cuda().to(memory_format=t.channels_last).eval()
    t.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    with t.inference_mode():
        for i, (x, label) in enumerate(
            DataLoader(data, batch_size=256, num_workers=12, pin_memory=True)
        ):
            sl = slice(i * 256, (i + 1) * 256)
            pred[sl] = m(load(x)).argmax(-1).cpu().numpy()
            image[sl] = x.numpy()
            y[sl] = label.numpy()
            if i % 400 == 0:
                print("GPU", sl.stop, round(time.monotonic() - start, 1), flush=True)
    image.flush()
    np.save(dest / "labels.npy", y)
    np.save(dest / "torch.npy", pred)
    print(
        "GPU errors",
        int((pred != y).any(1).sum()),
        "character errors",
        int((pred != y).sum()),
        flush=True,
    )


if __name__ == "__main__" and sys.argv[1] == "first":
    first()


def init():
    global engines, pixels
    from evaluate_cpu import session

    engines = [session(p, 1) for p in paths.values()]
    pixels = np.memmap(
        cache / "red.bin", dtype="uint8", mode="r", shape=(N, 1, 100, 120)
    )


def shard(k):
    start = k * 1000
    pred = np.empty((len(paths), 1000, 4), dtype=np.uint8)
    for i in range(0, 1000, 8):
        x = (pixels[start + i : start + i + 8].astype(np.float32) - 2) / 253
        for j, s in enumerate(engines):
            pred[j, i : i + 8] = s.run(None, {"image": x})[0].argmax(2)
    tmp = cache / f"{k}.tmp.npy"
    np.save(tmp, pred)
    tmp.replace(cache / f"{k}.npy")
    return k


def save(name, rows):
    with (dest / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def cpu():
    from multiprocessing import Pool
    from evaluate_cpu import session
    import onnxruntime as ort
    import platform

    assert sys.version_info[:2] == (3, 11) and ort.__version__ == "1.23.1"
    check = np.load(model / "check.npz")
    for name, p in paths.items():
        s = session(p, 1)
        assert s.get_providers() == ["CPUExecutionProvider"]
        if name == "fp32":
            z = s.run(None, {"image": check["image"]})[0]
            print("FP32 max abs diff", abs(z - check["logits"]).max())
            np.testing.assert_allclose(z, check["logits"], rtol=1e-4, atol=1e-4)
    digest = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in paths.items()}
    if (dest / "cpu.json").exists():
        assert json.loads((dest / "cpu.json").read_text())["sha256"] == digest
    (dest / "cpu.json").write_text(
        json.dumps(
            dict(
                sha256=digest,
                arch=platform.machine(),
                python=platform.python_version(),
                ort=ort.__version__,
                provider="CPUExecutionProvider",
            ),
            indent=2,
        )
    )
    todo = [i for i in range(N // 1000) if not (cache / f"{i}.npy").exists()]
    start = time.monotonic()
    with Pool(18, initializer=init) as pool:
        for j, k in enumerate(pool.imap_unordered(shard, todo), 1):
            if j % 50 == 0 or j == 1:
                print(
                    "CPU", j, len(todo), round(time.monotonic() - start, 1), flush=True
                )
    results = np.concatenate(
        [np.load(cache / f"{i}.npy") for i in range(N // 1000)], axis=1
    )
    for key, pred in zip(paths, results):
        np.save(dest / f"{key}.npy", pred)
    report()


def word(v):
    return "".join(chr(97 + i) for i in v.tolist())


def report():
    labels = np.load(dest / "labels.npy")
    predictions = {k: np.load(dest / f"{k}.npy") for k in ["torch", *paths]}
    bad = {k: (p != labels).any(1) for k, p in predictions.items()}
    rows = []
    for k, p in predictions.items():
        assert p.shape == (N, 4) and p.max() < 26
        rows.append(
            dict(
                model=k,
                images=N,
                errors=bad[k].sum(),
                exact=1 - bad[k].mean(),
                char_errors=(p != labels).sum(),
                char_accuracy=(p == labels).mean(),
                different_from_torch=(p != predictions["torch"]).any(1).sum(),
            )
        )
    save("accuracy.csv", rows)
    print(rows, flush=True)
    ids = np.flatnonzero(np.stack(list(bad.values())).any(0))
    save(
        "errors.csv",
        [
            dict(
                index=i,
                truth=word(labels[i]),
                **{k: word(p[i]) for k, p in predictions.items()},
            )
            for i in ids
        ],
    )
    save(
        "paired.csv",
        [
            dict(
                a=a,
                b=b,
                a_wrong_only=sum((bad[a] & ~bad[b]).tolist()),
                b_wrong_only=sum((bad[b] & ~bad[a]).tolist()),
                both_wrong=(bad[a] & bad[b]).sum(),
            )
            for a, b in [("fp32", "int8"), ("fp32", "mixed"), ("int8", "mixed")]
        ],
    )


if __name__ == "__main__" and sys.argv[1] == "cpu":
    cpu()


def bench():
    from evaluate_cpu import session

    pixels = np.memmap(
        cache / "red.bin", dtype="uint8", mode="r", shape=(N, 1, 100, 120)
    )
    xs = (pixels[::1000].astype(np.float32) - 2) / 253
    samples = [{"image": x[None]} for x in xs]
    rows = []
    for threads in (1, 4):
        # Rotate test order between rounds. No concurrent benchmark workers.
        timings = {k: [] for k in paths}
        for r in range(3):
            order = list(paths)
            for k in order[r:] + order[:r]:
                s = session(paths[k], threads)
                for x in samples[:50]:
                    s.run(None, x)
                for x in samples:
                    start = time.perf_counter_ns()
                    s.run(None, x)
                    timings[k].append((time.perf_counter_ns() - start) / 1e6)
                del s
        for k, v in timings.items():
            rows.append(
                dict(
                    model=k,
                    bytes=paths[k].stat().st_size,
                    threads=threads,
                    n=len(v),
                    mean_ms=np.mean(v),
                    p50_ms=np.median(v),
                    p95_ms=np.percentile(v, 95),
                    p99_ms=np.percentile(v, 99),
                )
            )
            print(rows[-1], flush=True)
    save("latency.csv", rows)


def package():
    from zipfile import ZipFile, ZIP_DEFLATED
    import tempfile, subprocess

    with ZipFile(model / "cpu_deploy.zip", "w", ZIP_DEFLATED) as z:
        for key in ("fp32", "int8"):
            z.write(paths[key], paths[key].name)
        for n in ("predict.py", "requirements-cpu.txt"):
            z.write(ROOT / n, n)
        for n in (
            "accuracy.csv",
            "latency.csv",
            "paired.csv",
            "manifest.json",
            "cpu.json",
            "README.md",
        ):
            z.write(dest / n, n)
        z.write(ROOT / "size_study/examples/baxo/img_0001.png", "example.png")
    with tempfile.TemporaryDirectory() as d:
        with ZipFile(model / "cpu_deploy.zip") as z:
            z.extractall(d)
        for fname in ("model.onnx", "int8.onnx"):
            result = subprocess.check_output(
                [sys.executable, "predict.py", fname, "example.png"], cwd=d, text=True
            )
            assert result.strip().endswith("baxo"), result
            print(fname, result.strip())


if __name__ == "__main__" and sys.argv[1] == "bench":
    bench()
if __name__ == "__main__" and sys.argv[1] == "package":
    package()
