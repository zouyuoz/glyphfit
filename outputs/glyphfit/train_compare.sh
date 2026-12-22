#!/usr/bin/env bash
# Run in a fresh project copy. Existing checkpoint directories are protected.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
gpu=../../work/env/bin/python
cpu=../../work/ort311/bin/python
mkdir -p models
for name in small medium small_pruned small_extended; do
    if [[ -d "models/$name" ]]; then echo "Existing models/$name. Preserve it before rerunning." >&2; exit 1; fi
done
"$gpu" train_ocr.py small
"$gpu" train_ocr.py medium
"$gpu" prune_ocr.py
"$gpu" train_ocr.py small --resume models/medium/pruned.pt --tag _pruned --steps 2400
"$gpu" train_ocr.py small --resume models/small/best.pt --tag _extended --steps 3200
"$gpu" compare_ocr.py
for name in small medium small_pruned small_extended; do
    "$gpu" export_ocr.py "$name"
    "$cpu" quantize_cpu.py "models/$name"
    "$cpu" evaluate_cpu.py "models/$name/model.onnx" "models/$name/int8.onnx" --synthetic 10000
done
"$cpu" ensemble.py
"$cpu" evaluate_cpu.py models/ensemble/int8.onnx models/ensemble/model.onnx --synthetic 10000
"$cpu" benchmark_cpu.py
"$cpu" verify_int8.py
"$cpu" package_ocr.py
