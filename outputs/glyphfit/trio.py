from pathlib import Path
import json, csv, random, sys, time, itertools
from multiprocessing import Pool
import numpy as np
from PIL import Image
from generate import generate, ROOT
from evaluate_cpu import session
from split_ocr import vocabulary

out = ROOT / "models/trio"
names = ["Rice4", "Latin48", "Alnum64"]
ref = ROOT / "models/small_exp1220_0321/million"
labels = np.load(ref / "labels.npy")
chars = [json.loads((out / n / "charsets.json").read_text())["charset"] for n in names]


def save(name, rows):
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def engine(i, t=1):
    return session(out / names[i] / "model.onnx", t)


def prep(im, i, opt):
    if i == 0:
        return (np.asarray(im)[:, :, 0].astype("f")[None, None] - 2) / 253
    w, mode, norm, *resize = opt
    if mode == "L":
        im = im.convert("L")
    if mode == "red":
        im = im.getchannel(0)
    im = im.resize(
        (w, 48 if i == 1 else 64),
        getattr(Image.Resampling, resize[0] if resize else "BILINEAR"),
    )
    if i == 1 and im.mode == "L":
        im = im.convert("RGB")
    a = np.asarray(im, dtype="f") / 255
    if mode == "BGR":
        a = a[:, :, ::-1]
    if norm == "signed":
        a = 2 * a - 1
    if norm == "standard":
        a = (a - 0.456) / 0.224
    if norm == "imagenet":
        a = (a - np.array([0.485, 0.456, 0.406], "f")) / np.array(
            [0.229, 0.224, 0.225], "f"
        )
    if norm == "invert":
        a = 1 - 2 * a
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None] if i == 1 else a[None, None])


def decode(y, i):
    if not i:
        return "".join(chars[i][j] for j in y[0].argmax(-1))
    return "".join(chars[i][j] for j, _ in itertools.groupby(y[0].tolist()) if j)


def options(i):
    for w in [58, 120, 160] if i == 1 else [200, 77]:
        for mode in ["RGB", "BGR", "L"] if i == 1 else ["L", "red"]:
            for norm in (
                ["signed", "unit", "imagenet", "invert"]
                if i == 1
                else ["standard", "unit", "signed", "invert"]
            ):
                yield w, mode, norm


def init():
    global models, words
    models = [engine(i) for i in range(3)]
    words = vocabulary("test")


def pilot(arg):
    i, opt, n = arg
    rng = random.Random(603201)
    val = vocabulary("val")
    correct = 0
    examples = []
    for k in range(n):
        word = rng.choice(val)
        im = generate(word, rng)[0]
        pred = decode(models[i].run(None, {"input1": prep(im, i, opt)})[0], i)
        correct += word == pred
        if k < 3:
            examples.append((word, pred))
    return dict(model=names[i], opt=opt, n=n, correct=correct, examples=examples)


if __name__ == "__main__" and sys.argv[1] == "pilot":
    with Pool(12, initializer=init) as pool:
        rows = pool.map(pilot, [(i, opt, 128) for i in (1, 2) for opt in options(i)], 1)
        save("pilot.csv", rows)
        finalists = [
            (i, r["opt"], 2048)
            for i in (1, 2)
            for r in sorted(
                [x for x in rows if x["model"] == names[i]], key=lambda x: -x["correct"]
            )[:5]
        ]
        results = pool.map(pilot, finalists, 1)
        save("validation.csv", results)
        opts = [None] + [
            max([r for r in results if r["model"] == n], key=lambda r: r["correct"])[
                "opt"
            ]
            for n in names[1:]
        ]
        (out / "settings.json").write_text(json.dumps(opts))
        print(opts)

cache = ROOT.parents[1] / "work/trio_final"


def shard(k):
    opts = json.loads((out / "settings.json").read_text())
    pred = []
    for idx in range(k * 1000, (k + 1) * 1000):
        rng = random.Random(f"204126701/test/{idx}")
        w = rng.choice(words)
        assert w == "".join(chr(97 + int(c)) for c in labels[idx])
        im = generate(w, rng)[0]
        pred.append(
            [
                decode(
                    s.run(None, {"input1" if i else "image": prep(im, i, opts[i])})[0],
                    i,
                )
                for i, s in enumerate(models)
            ]
        )
    a = np.array(pred, dtype="S")
    tmp = cache / f"{k}.tmp.npy"
    np.save(tmp, a)
    tmp.replace(cache / f"{k}.npy")
    return k


if __name__ == "__main__" and sys.argv[1] == "run":
    cache.mkdir(exist_ok=True)
    assert len(vocabulary("test")) == 45691
    start = time.monotonic()
    tasks = [i for i in range(1000) if not (cache / f"{i}.npy").exists()]
    with Pool(18, initializer=init) as pool:
        for j, k in enumerate(pool.imap_unordered(shard, tasks), 1):
            if j % 25 == 0 or j == 1:
                print(j, len(tasks), round(time.monotonic() - start, 1), flush=True)
