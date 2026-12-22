"""Pure Python/Pillow pieces shared by training and inference."""

import string
import numpy as np
from PIL import Image

CHARS = [" "] + list(string.ascii_lowercase)
BLANK = 0


def preprocess(image, width, height):
    # Match ddddocr 1.5.6 classification with custom weights, channel=1, word=false.
    if width == -1:
        width = int(image.width * (height / image.height))
    if width < 4:
        raise ValueError("image is too narrow for two horizontal pooling stages")
    image = image.resize((width, height), Image.Resampling.LANCZOS).convert("L")
    return (np.asarray(image, dtype=np.float32)[None] / 255.0 - 0.456) / 0.224


def decode(ids, charset=CHARS):
    last = BLANK
    result = []
    for idx in ids:
        idx = int(idx)
        if idx != last and idx != BLANK:
            result.append(charset[idx])
        last = idx  # blank resets the repeat filter
    return "".join(result)
