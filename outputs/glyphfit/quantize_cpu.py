"""Static calibration on synthetic training words only."""

import random
import sys
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from generate import ROOT, generate


class Calibration(CalibrationDataReader):
    def __init__(self):
        rng = random.Random(1224)
        excluded = {p.name for p in (ROOT / "targets").iterdir()}
        self.batches = []
        for _ in range(16):
            images = []
            while len(images) < 16:
                n = (rng.randrange(91400, 26**4) * 104729 + 7919) % 26**4
                word = "".join(chr(97 + (n // 26**i) % 26) for i in (3, 2, 1, 0))
                if word not in excluded:
                    images.append(np.asarray(generate(word, rng)[0])[:, :, 0])
            self.batches.append(
                {"image": (np.stack(images)[:, None].astype(np.float32) - 2) / 253}
            )
        self.rewind()

    def rewind(self):
        self.iterator = iter(self.batches)

    def get_next(self):
        return next(self.iterator, None)


for folder in sys.argv[1:]:
    path = Path(folder)
    quantize_static(
        str(path / "model.onnx"),
        str(path / "int8.onnx"),
        Calibration(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
