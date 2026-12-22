"""Independent random spot-check from generator seed and cached bytes."""

import random, json
import numpy as np
from million import model, N, cache, dest, seed, paths, word
from generate import generate
from split_ocr import vocabulary
from evaluate_cpu import session

labels = np.load(dest / "labels.npy")
pred = np.load(dest / "torch.npy")
vocab = vocabulary("test")
unique, count = np.unique(labels, axis=0, return_counts=True)
assert set(map(word, unique)) == set(vocab)
pixels = np.memmap(cache / "red.bin", dtype="uint8", mode="r", shape=(N, 1, 100, 120))
s = session(paths["fp32"], 1)
for i in random.Random(998).sample(range(N), 256):
    rng = random.Random(f"{seed}/test/{i}")
    expected = rng.choice(vocab)
    image = np.asarray(generate(expected, rng)[0])[:, :, 0]
    assert word(labels[i]) == expected and np.array_equal(image, pixels[i, 0])
    got = s.run(None, {"image": (image[None, None].astype(np.float32) - 2) / 253})[
        0
    ].argmax(2)[0]
    assert word(got) == expected
stats = dict(
    total=len(labels),
    unique=len(unique),
    min_count=int(count.min()),
    max_count=int(count.max()),
    incorrect=int((labels != pred).any(1).sum()),
    shuffled_matches=int((labels == np.roll(pred, 1, axis=0)).all(1).sum()),
    replayed=256,
)
print(stats)
(dest / "checks.json").write_text(json.dumps(stats, indent=2))
