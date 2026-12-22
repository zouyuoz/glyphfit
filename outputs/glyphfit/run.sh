#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
python_bin="$here/../../work/env/bin/python"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
exec "$python_bin" -u "$here/run.py" "$@"
