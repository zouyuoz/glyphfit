"""Measure steady-state CPU inference with prepared inputs, one model at a time."""

import csv
from time import perf_counter_ns

import numpy as np

from evaluate_cpu import ROOT, session

rows = []
for folder in sorted((ROOT / "models").iterdir()):
    if not folder.is_dir():
        continue
    inputs = np.load(folder / "check.npz")["image"]
    for model in sorted(folder.glob("*.onnx")):
        for threads in (1, 4):
            s = session(model, threads)
            times = []
            for i in range(550):
                arr = {"image": inputs[i % 32 : i % 32 + 1]}
                start = perf_counter_ns()
                s.run(None, arr)
                if i >= 50:
                    times.append((perf_counter_ns() - start) / 1e6)
            row = dict(
                model=folder.name,
                format=model.stem,
                threads=threads,
                bytes=model.stat().st_size,
                p50_ms=np.median(times),
                p95_ms=np.percentile(times, 95),
            )
            rows.append(row)
            print(row, flush=True)
with (ROOT / "models/latency.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
