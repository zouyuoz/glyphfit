#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$root/work/env/bin/python" "$root/outputs/glyphfit/train_replay.py" "$@"
