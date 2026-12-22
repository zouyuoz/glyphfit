#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=../../reports/bcd-10m
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cpu=../../work/ctc311/bin/python
py=../../work/env/bin/python
trap 'echo "FAILED line $LINENO" > "$out/status.txt"' ERR
while [[ -r /proc/$1/cmdline ]] && grep -aq bcd_eval.py /proc/$1/cmdline; do
  echo "Testing $(find models/replay/query40_50k/test_816320475 -name '????????.npz' | wc -l) / 1000 blocks" > "$out/status.txt"
  sleep 15
done
echo "Checking completeness" > "$out/status.txt"
nice -n 8 "$cpu" -u bcd_eval.py
echo "Analyzing" > "$out/status.txt"
"$py" bcd_report.py
"$py" bcd_plots.py
echo "Verifying errors and near misses" > "$out/status.txt"
"$cpu" bcd_gallery.py
"$py" bcd_summary.py
echo "DONE $(date -Iseconds)" > "$out/status.txt"
