set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=../../work/env/bin/python
cpu=../../work/ort311/bin/python
if [ ! -f models/focus/hard.json ]; then "$py" focus.py mine; fi
for m in control mixed; do
 "$py" focus.py "$m" > models/focus/$m.log
 "$cpu" quantize_cpu.py models/small_$m
done
"$cpu" focus_ensemble.py
"$cpu" focus_eval.py > models/focus/eval.log
"$cpu" focus_review.py
"$cpu" focus_stats.py
