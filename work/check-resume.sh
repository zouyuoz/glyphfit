set -e
args=(--model dw-nano --device cpu --steps 8 --batch 8 --workers 0 --val-every 4 --val-size 4 --out work/tiny-restart)
bash train_tiny.sh "${args[@]}" >work/restart.log 2>&1 &
pid=$!
while ! test -f work/tiny-restart/checkpoint.pt; do kill -0 "$pid" || exit 1; sleep 0.01; done
kill "$pid" || true
wait "$pid" || true
bash train_tiny.sh "${args[@]}" --resume >>work/restart.log 2>&1
cat work/tiny-restart/progress.jsonl
