"""Compare three INT8 ensembles, sharing the unchanged pruned branch."""

import csv, random
from multiprocessing import Pool
import numpy as np
from PIL import Image
from evaluate_cpu import ROOT, session
from generate import generate
from gd_spacing import render
from split_ocr import vocabulary

base = ROOT / "models"
out = base / "focus"
names = ["original", "control", "mixed"]


def init():
    global engines, words
    words = vocabulary("test")
    engines = [
        session(base / f"small_{m}/int8.onnx", 1)
        for m in ["pruned", "extended", "control", "mixed"]
    ]


def overlap(w, j, d):
    v = list(zip(d["clockwise_deg"], [p * 4 / 3 for p in d["size_pt"]]))

    def mask(ids):
        return (
            render(
                "".join(w[k] for k in ids),
                [v[k] for k in ids],
                [d["x"][k] for k in ids],
            )[:, :, 0]
            > 128
        )

    a = mask([j])
    return float((a & mask([k for k in range(4) if k != j])).sum() / max(1, a.sum()))


def predict(im):
    inputs = {
        "image": (np.asarray(im)[:, :, 0].astype(np.float32)[None, None] - 2) / 253
    }
    a, *rest = [s.run(None, inputs)[0] for s in engines]
    return ["".join(chr(97 + c) for c in (a + b).argmax(-1)[0]) for b in rest]


def run(chunk):
    rows = []
    for i in range(chunk * 2000, (chunk + 1) * 2000):
        group = "original100k" if i < 100000 else "fresh100k"
        idx = i % 100000
        rng = random.Random(
            f"independent-2026-{idx}" if i < 100000 else f"focus-eval/{idx}"
        )
        w = rng.choice(words)
        im, d = generate(w, rng)
        predictions = predict(im)
        if all(p == w for p in predictions):
            continue
        r = dict(group=group, index=idx, truth=w)
        for name, p in zip(names, predictions):
            r[name] = p
            errors = []
            for j, (a, b) in enumerate(zip(w, p)):
                if a == b:
                    continue
                errors.append(
                    "il"
                    if set((a, b)) == {"i", "l"}
                    else "focus"
                    if overlap(w, j, d) < 0.30
                    else "other"
                )
            r[name + "_type"] = "+".join(errors)
        rows.append(r)
    return rows


def write(file, rows):
    with (out / file).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with Pool(12, initializer=init) as pool:
        rows = []
        for n, items in enumerate(pool.imap(run, range(100)), 1):
            rows.extend(items)
            if n % 10 == 0:
                print(n, flush=True)
            if n == 50:
                write("original.csv", rows)
    write("errors.csv", rows)
    old = {
        int(r["index"]): r for r in csv.DictReader(open(base / "review40/details.csv"))
    }
    review = []
    for r in rows:
        if r["group"] == "original100k" and r["original"] != r["truth"]:
            ref = old[r["index"]]
            assert ref["prediction"] == r["original"] and ref["truth"] == r["truth"]
            review.append(dict(no=ref["no"], **r))
    assert len(review) == 40
    write("review.csv", review)
    summary = []
    for group in ["original100k", "fresh100k"]:
        for name in names:
            bad = [r for r in rows if r["group"] == group and r[name] != r["truth"]]
            kinds = [r[name + "_type"] for r in bad]
            summary.append(
                dict(
                    group=group,
                    model=name,
                    errors=len(bad),
                    exact=1 - len(bad) / 100000,
                    focus=sum("focus" in k for k in kinds),
                    il=sum("il" in k for k in kinds),
                    other=sum("other" in k for k in kinds),
                )
            )
    write("summary.csv", summary)
    init()
    real = []
    for f in sorted((ROOT / "targets").glob("*/*.png")):
        pred = predict(Image.open(f).convert("RGB"))
        real.append(
            dict(
                file=str(f.relative_to(ROOT / "targets")),
                truth=f.parent.name,
                **dict(zip(names, pred)),
            )
        )
    write("real.csv", real)
    print(summary)
    print([sum(r[name] != r["truth"] for r in real) for name in names])
