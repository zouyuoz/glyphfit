"""F2 training with proportional hard sampling across batches."""
from train_f import main

if __name__ == '__main__':
    main(f2=True)

"""
nohup bash train_f2.sh \
    --model 56 \
    --fast \
    --distill \
    --alpha 0.5 \
    --temperature 3 \
    --steps 2000000 \
    --batch 256 \
    --workers 8 \
    --lr 0.005 \
    --warmup 1000 \
    --online-every 2000 \
    --seed 1224 \
    --out outputs/glyphfit/models/hard/f2_56_b256_2M \
    > f2_56_2M.log 2>&1 &
"""