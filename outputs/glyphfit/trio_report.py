"""Aggregate paired predictions and measure single-image latency without competing workers."""

from trio import (
    out,
    names,
    cache,
    labels,
    ref,
    save,
    engine,
    prep,
    decode,
    generate,
    vocabulary,
)
import sys, json, time, random, csv, gzip, hashlib, platform
from collections import Counter
import numpy as np
import onnxruntime as ort

opts = json.loads((out / "settings.json").read_text())


def distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for j, c in enumerate(a, 1):
        cur = [j]
        for k, d in enumerate(b, 1):
            cur.append(min(prev[k] + 1, cur[-1] + 1, prev[k - 1] + (c != d)))
        prev = cur
    return prev[-1]


def report():
    a = np.concatenate([np.load(cache / f"{i}.npy") for i in range(1000)])
    assert a.shape == (1000000, 3)
    truth = (labels + 97).view("S4").ravel()
    assert np.array_equal(truth, (np.load(ref / "int8.npy") + 97).view("S4").ravel())
    counts = Counter(truth.tolist())
    assert (len(counts), min(counts.values()), max(counts.values())) == (45691, 5, 44)
    rows = []
    for i, n in enumerate(names):
        pred = a[:, i]
        bad = pred != truth
        lengths = np.char.str_len(pred)
        edits = sum(
            distance(x, y) for x, y in zip(truth[bad].tolist(), pred[bad].tolist())
        )
        rows.append(
            dict(
                model=n,
                bytes=(out / n / "model.onnx").stat().st_size,
                images=len(a),
                exact=float(1 - bad.mean()),
                errors=int(bad.sum()),
                CER=edits / 4000000,
                edits=edits,
                shorter=int((lengths < 4).sum()),
                longer=int((lengths > 4).sum()),
                case_insensitive=float((np.char.lower(pred) == truth).mean()),
            )
        )
    print(rows, flush=True)
    save("accuracy.csv", rows)
    with gzip.open(
        out / "predictions.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=4
    ) as f:
        w = csv.writer(f)
        w.writerow(["index", "truth", *names])
        for j, (word, values) in enumerate(zip(truth, a)):
            w.writerow([j, word.decode(), *[v.decode() for v in values]])
    print("predictions saved", flush=True)


def bench():
    images = []
    words = vocabulary("test")
    for idx in range(0, 1000000, 1000):
        rng = random.Random(f"204126701/test/{idx}")
        images.append(generate(rng.choice(words), rng)[0])
    rows = []
    for threads in (1, 4):
        totals = [[[], []] for n in names]
        for rotation in range(3):
            for j in range(3):
                i = (j + rotation) % 3
                s = engine(i, threads)
                key = s.get_inputs()[0].name
                for k, im in enumerate(images[:50] + images):
                    t0 = time.perf_counter_ns()
                    inp = {key: prep(im, i, opts[i])}
                    t1 = time.perf_counter_ns()
                    y = s.run(None, inp)[0]
                    t2 = time.perf_counter_ns()
                    p = decode(y, i)
                    t3 = time.perf_counter_ns()
                    if k >= 50:
                        totals[i][0].append((t2 - t1) / 1e6)
                        totals[i][1].append((t3 - t0) / 1e6)
                del s
        for i, n in enumerate(names):
            for scope, v in zip(("inference", "with_pre_post"), totals[i]):
                rows.append(
                    dict(
                        model=n,
                        threads=threads,
                        scope=scope,
                        samples=len(v),
                        mean_ms=np.mean(v),
                        p50_ms=np.median(v),
                        p95_ms=np.percentile(v, 95),
                    )
                )
        save("latency.csv", rows)
        print(threads, "threads done", flush=True)


if __name__ == "__main__":
    assert ort.__version__ == "1.23.1" and sys.version_info[:2] == (3, 11)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                seed=204126701,
                ort=ort.__version__,
                platform=platform.machine(),
                python=platform.python_version(),
                models={
                    n: hashlib.sha256((out / n / "model.onnx").read_bytes()).hexdigest()
                    for n in names
                },
            ),
            indent=2,
        )
    )
    report()
    bench()
