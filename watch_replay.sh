#!/usr/bin/env bash
set -eu
root="$(cd -- "$(dirname -- "$0")" && pwd)"
tail -n 9 -f -- "${1:-replay50k.log}" | python3 "$root/outputs/glyphfit/replay_log.py"
