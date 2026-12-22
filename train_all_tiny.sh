#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$root/train_tiny.sh" --suite --fast --steps 20000 --batch 512 --workers 8 \
  --val-size 10000 --val-every 500 --out "$root/outputs/glyphfit/models/tiny/overnight" "$@"
