set -e
python train.py --steps 1000 --interval 100 --out phase2 --methods Geometric --losses corner pixel multi hybrid
python train.py --steps 1000 --interval 100 --out target --methods Geometric --losses mse --target-only
python train.py --steps 1000 --interval 100 --out holdout --methods Geometric --losses mse --holdout
