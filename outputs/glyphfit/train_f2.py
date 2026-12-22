"""F2 training with two low-overlap mm examples per batch."""
from train_f import main

if __name__ == '__main__':
    main(f2=True)

"""
nohup bash train_f2.sh \
    --model nano \
    --fast \
    --distill \
    --alpha 0.5 \
    --temperature 3 \
    --steps 500000 \
    --batch 64 \
    --workers 8 \
    --lr 0.005 \
    --warmup 1000 \
    --online-every 2000 \
    --seed 1224 \
    --out outputs/glyphfit/models/hard/f2_nano_b64_500k \
    > f2_nano_500k.log 2>&1 &
"""