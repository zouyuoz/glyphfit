#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "$root/work/ctc311/bin/python" "$root/outputs/glyphfit/verify_ctc.py" "$@"
