"""CPU-only inference for one or more RGB 120x100 PNG files."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def preprocess(paths):
    reds = []
    for path in paths:
        with Image.open(path) as im:
            if im.size != (120, 100):
                raise ValueError(f"{path}: expected 120x100, got {im.size}")
            reds.append(np.asarray(im.convert("RGB"))[:, :, 0])
    return (np.stack(reds)[:, None].astype(np.float32) - 2) / 253


def predict(session, paths):
    scores = session.run(["logits"], {"image": preprocess(paths)})[0]
    return ["".join(chr(97 + n) for n in row) for row in scores.argmax(axis=2)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        str(args.model), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    for start in range(0, len(args.images), 64):
        batch = args.images[start : start + 64]
        for path, word in zip(batch, predict(session, batch)):
            print(path, word, sep="\t")
