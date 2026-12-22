"""Collect the CPU results and build portable inference archives."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
models = root / "models"
rows = []
for path in sorted(models.glob("*/*.metrics.json")):
    metrics = json.loads(path.read_text())
    rows.append(
        dict(
            model=path.parent.name,
            precision="INT8" if path.stem == "int8.metrics" else "FP32",
            bytes=metrics["bytes"],
            real_errors=metrics["real"]["errors"],
            real_exact=metrics["real"]["exact"],
            synthetic_errors=metrics["synthetic"]["errors"],
            synthetic_exact=metrics["synthetic"]["exact"],
            synthetic_char=metrics["synthetic"]["char"],
        )
    )
with (models / "comparison.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for name in ("small_pruned", "small_extended", "ensemble"):
    for variant in ("model", "int8"):
        with ZipFile(models / f"{name}_{variant}.zip", "w", ZIP_DEFLATED) as archive:
            for file in ("predict.py", "requirements-cpu.txt"):
                archive.write(root / file, file)
            archive.write(models / "README.md", "README.md")
            archive.write(models / name / f"{variant}.onnx", "model.onnx")
            archive.write(models / name / f"{variant}.metrics.json", "metrics.json")
            archive.write(root / "size_study/examples/baxo/img_0001.png", "example.png")
