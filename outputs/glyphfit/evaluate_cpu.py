"""Run with Python 3.11, onnxruntime 1.23.1, numpy and pillow."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from predict import preprocess

ROOT = Path(__file__).resolve().parent


def session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )




def evaluate(path, threads, synthetic):
    s = session(path, threads)
    assert s.get_providers() == ["CPUExecutionProvider"]

    def run(x):
        return s.run(["logits"], {"image": x})[0]

    test = np.load(path.parent / "check.npz")
    logits = run(test["image"])
    delta = float(np.abs(logits - test["logits"]).max())
    matches = int((logits.argmax(2) == test["logits"].argmax(2)).all(1).sum())
    if path.name == "model.onnx":
        np.testing.assert_allclose(logits, test["logits"], atol=1e-4, rtol=1e-4)
    x = test["image"][:1]
    for _ in range(30):
        run(x)
    times = []
    for _ in range(300):
        start = time.perf_counter_ns()
        run(x)
        times.append((time.perf_counter_ns() - start) / 1e6)
    stats = dict(
        arch=platform.machine(),
        python=platform.python_version(),
        ort=ort.__version__,
        threads=threads,
        bytes=path.stat().st_size,
        max_error=delta,
        matched_of_32=matches,
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
    )
    paths = sorted((ROOT / "targets").glob("*/*.png"))

    def score(name, batches):
        errors = []
        total = chars = 0
        for images, labels, keys in batches:
            predictions = run(images).argmax(2)
            for pred, truth, key in zip(predictions, labels, keys):
                word = "".join(chr(97 + v) for v in pred)
                total += 1
                chars += sum(a == b for a, b in zip(word, truth))
                if word != truth:
                    errors.append((key, truth, word))
        with path.with_suffix("." + name + ".csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["sample", "truth", "prediction"])
            w.writerows(errors)
        stats[name] = dict(
            total=total,
            errors=len(errors),
            exact=1 - len(errors) / total,
            char=chars / (4 * total),
        )

    score(
        "real",
        (
            (preprocess(p), [v.parent.name for v in p], [v.name for v in p])
            for i in range(0, len(paths), 64)
            for p in [paths[i : i + 64]]
        ),
    )
    if synthetic:
        import random

        from generate import generate
        from split_ocr import vocabulary

        words = vocabulary("test")

        def batches():
            rng = random.Random(123)
            for i in range(0, synthetic, 64):
                labels = rng.choices(words, k=min(64, synthetic - i))
                x = np.stack([np.asarray(generate(w, rng)[0])[:, :, 0] for w in labels])
                yield (
                    (x[:, None].astype(np.float32) - 2) / 253,
                    labels,
                    range(i, i + len(labels)),
                )

        score("synthetic", batches())
    print(path, stats, flush=True)
    path.with_suffix(".metrics.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--synthetic", type=int, default=0)
    args = cli.parse_args()
    for m in args.models:
        evaluate(m, args.threads, args.synthetic)
