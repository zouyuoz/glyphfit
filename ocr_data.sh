#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
python_bin="$root/work/env/bin/python"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
exec "$python_bin" "$root/outputs/glyphfit/ocr_data.py" "$@"
