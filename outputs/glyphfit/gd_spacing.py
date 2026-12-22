"""libgd glyph metrics and optional direct rendering at 96 dpi."""
import ctypes as C
import ctypes.util
import io
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image

font = str(Path(__file__).resolve().parent/'assets/SpicyRice-Regular.ttf').encode()
lib = C.CDLL(ctypes.util.find_library('gd') or 'libgd.so.3')
ptr, integer = C.c_void_p, C.c_int
ints = C.POINTER(integer)
def bind(name, result, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f

text = bind('gdImageStringFT', C.c_char_p, ptr, ints, integer, C.c_char_p,
            C.c_double, C.c_double, integer, integer, C.c_char_p)
create = bind('gdImageCreateTrueColor', ptr, integer, integer)
fill = bind('gdImageFilledRectangle', None, ptr, *([integer]*5))
png = bind('gdImagePngPtr', ptr, ptr, ints)
free = bind('gdFree', None, ptr)
destroy = bind('gdImageDestroy', None, ptr)

def glyph(c, pt, deg, image=None, x=0, y=0):
    box = (integer*8)()
    error = text(image, box, 0xffffff, font, pt, -math.radians(deg), x, y, c.encode())
    if error:
        raise RuntimeError(error.decode())
    return box[2]-x

@lru_cache(None)
def step(c, pt, deg):
    return glyph(c, pt, deg)-2

def origins(word, values):
    x = [10]
    for c,(deg,em) in zip(word[:3],values):
        x.append(x[-1]+step(c,round(.75*em),round(deg)))
    return x

def render(word, values, xs):
    image = create(120,100)
    if not image:
        raise MemoryError()
    try:
        fill(image,0,0,119,99,0x026cdf)
        for c,(deg,em),x in zip(word,values,xs):
            glyph(c,round(.75*em),round(deg),image,x,68)
        size = integer()
        buf = png(image,C.byref(size))
        if not buf:
            raise RuntimeError('PNG encoding failed')
        try:
            return np.array(Image.open(io.BytesIO(C.string_at(buf,size.value))).convert('RGB'))
        finally:
            free(buf)
    finally:
        destroy(image)


@lru_cache(maxsize=4096)
def word_width(word):
    """Measure the entire unrotated word at 30 pt, including left overhang."""
    box = (integer*8)()
    error = text(None, box, 0xffffff, font, 30, 0, 0, 0, word.encode())
    if error:
        raise RuntimeError(error.decode())
    return box[2]-box[0]
