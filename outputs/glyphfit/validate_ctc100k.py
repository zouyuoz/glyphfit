"""Re-evaluate the exported CNN + CTC on the original synthetic validation split."""
import json
import random
import numpy as np
import onnxruntime as ort
from ctc_common import decode, preprocess
from generate import ROOT, generate
from split_ocr import vocabulary


def main():
    folder = ROOT / 'models/ctc/ctc100k'
    cfg = json.loads((folder / 'config.json').read_text())
    words = vocabulary('val')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(folder / 'custom.onnx'), opts,
                                   providers=['CPUExecutionProvider'])
    count = cfg['val_size']
    errors = 0
    for start in range(0, count, 32):
        images, labels = [], []
        for i in range(start, min(count, start + 32)):
            rng = random.Random(f"ctc/{cfg['seed']}/val/{i}")
            word = rng.choice(words)
            labels.append(word)
            images.append(preprocess(generate(word, rng)[0], cfg['width'], cfg['height']))
        ids = session.run(None, {'input1': np.stack(images)})[0]
        errors += sum(decode(row) != label for row, label in zip(ids, labels, strict=True))
    print(f'CNN + CTC validation: {count-errors}/{count} correct, {errors} errors')


if __name__ == '__main__':
    main()
