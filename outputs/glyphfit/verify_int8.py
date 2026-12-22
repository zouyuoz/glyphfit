"""Fresh paired CPU-only evaluation using ONNX Runtime and 100,000 samples."""

import csv
import random
from multiprocessing import Pool
import numpy as np
from evaluate_cpu import ROOT, session
from generate import generate
from split_ocr import vocabulary

names = ["small_extended", "small_pruned"]


def worker(chunk):
    engines = [session(ROOT / "models" / name / "int8.onnx", 1) for name in names]
    words = vocabulary("test")
    errors = []
    for i in range(chunk * 10000, (chunk + 1) * 10000):
        rng = random.Random(f"independent-2026-{i}")
        word = rng.choice(words)
        x = np.asarray(generate(word, rng)[0])[:, :, 0].astype(np.float32)
        inputs = {"image": (x[None, None] - 2) / 253}
        outputs = [s.run(None, inputs)[0] for s in engines]
        for name, logits in zip(names + ["ensemble"], outputs + [sum(outputs) / 2]):
            pred = "".join(chr(97 + c) for c in logits.argmax(-1)[0])
            if pred != word:
                errors.append([i, name, word, pred])
    return errors


if __name__ == "__main__":
    with Pool(10) as pool:
        errors = sum(pool.map(worker, range(10)), [])
    with (ROOT / "models/cpu100k_errors.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["index", "model", "word", "predicted"])
        w.writerows(errors)
    with (ROOT / "models/cpu100k.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["model", "images", "errors", "exact", "char_errors", "char_accuracy"]
        )
        for name in names + ["ensemble"]:
            subset = [r for r in errors if r[1] == name]
            n = len(subset)
            chars = sum(
                a != b for _, _, word, pred in subset for a, b in zip(word, pred)
            )
            w.writerow([name, 100000, n, 1 - n / 100000, chars, 1 - chars / 400000])
            print(name, n, chars)
