"""Generate four-letter samples without training images or model outputs."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import re
from PIL import Image
if __package__:
    from .gd_spacing import word_width, origins, render
else:
    from gd_spacing import word_width, origins, render

ROOT = Path(__file__).resolve().parent


def font_sizes(word):
    if not re.fullmatch('[a-z]{4}', word):
        raise ValueError('Expected four lowercase ASCII letters')
    width = word_width(word)
    # Empirical formula. Keep seven slots even when two quantize to the same pt.
    return tuple(464 * n // (5 * (width - 6)) for n in range(26, 33))


def generate(word, rng=None):
    rng = rng if rng is not None else random.Random()
    sizes = font_sizes(word)
    pts = [rng.choice(sizes) for _ in word]
    angles = [rng.randint(-10, 10) for _ in word]
    values = [(deg, pt*4/3) for deg, pt in zip(angles, pts)]
    xs = origins(word, values)
    image = Image.fromarray(render(word, values, xs))
    return image, dict(word=word, width_30pt=word_width(word), candidates_pt=sizes,
                       size_pt=pts, clockwise_deg=angles, x=xs, baseline=68)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('words', nargs='+')
    cli.add_argument('--count', type=int, default=1, help='images per word')
    cli.add_argument('--seed', type=int)
    cli.add_argument('--out', type=Path, default=ROOT/'generated'/datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    args = cli.parse_args()
    if args.count < 1 or len(set(args.words)) != len(args.words):
        cli.error('Use a positive count and distinct words')
    for word in args.words:
        if not re.fullmatch('[a-z]{4}', word):
            cli.error('Expected four lowercase ASCII letters per word')
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'samples.jsonl').open('w') as log:
        for word in args.words:
            (args.out/word).mkdir()
            print(word, font_sizes(word))
            for j in range(1, args.count+1):
                image, data = generate(word, rng)
                file = f'{word}/img_{j:04d}.png'
                image.save(args.out/file)
                log.write(json.dumps(dict(file=file, **data))+'\n')
    print(args.out)


if __name__ == '__main__':
    main()
