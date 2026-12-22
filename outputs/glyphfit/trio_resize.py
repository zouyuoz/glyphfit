import trio as T
from PIL import Image
from multiprocessing import Pool

orig = Image.Resampling.BILINEAR


def job(opt):
    i, w, r = opt
    old = Image.Image.resize

    def resize(self, size, resample, *args, **kw):
        return old(self, size, getattr(Image.Resampling, r), *args, **kw)

    Image.Image.resize = resize
    config = (w, "RGB", "imagenet") if i == 1 else (w, "L", "standard")
    try:
        row = T.pilot((i, config, 512))
        row["resample"] = r
        return row
    finally:
        Image.Image.resize = old


with Pool(4, initializer=T.init) as p:
    rows = p.map(
        job,
        [
            (i, w, r)
            for i, widths in [(1, [56, 57, 58, 59, 60]), (2, [200])]
            for w in widths
            for r in ["BILINEAR", "BICUBIC", "LANCZOS"]
        ],
    )
    T.save("resize.csv", rows)
