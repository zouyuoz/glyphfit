"""Paired review of target mistakes vs new mistakes."""

from focus_eval import out, base, write, names, session
from predict import predict
import csv
from collections import Counter
from PIL import Image, ImageDraw, ImageFont

refs = list(csv.DictReader(open(base / "review40/details.csv")))
files = [base / "review40" / f"{int(r['no']):02}_{r['index']}.png" for r in refs]
outputs = {mode: predict(session(out / f"{mode}.onnx", 1), files) for mode in names[1:]}
rows = []
for i, r in enumerate(refs):
    if {r["letter"], r["read_as"]} == {"i", "l"} or float(r["overlap"]) >= 0.3:
        continue
    rows.append(
        dict(
            no=r["no"],
            truth=r["truth"],
            original=r["prediction"],
            control=outputs["control"][i],
            mixed=outputs["mixed"][i],
            overlap=r["overlap"],
        )
    )
write("twelve.csv", rows)
sheet = Image.new("RGB", (752, 600), "#f3f6fa")
d = ImageDraw.Draw(sheet)
font = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 16
)
for k, r in enumerate(rows):
    x = 14 + 184 * (k % 4)
    y = 12 + 196 * (k // 4)
    sheet.paste(Image.open(files[int(r["no"]) - 1]), (x + 24, y))
    d.text(
        (x + 15, y + 102),
        f"#{int(r['no']):02}   {r['truth']}",
        font=font,
        fill="#132339",
    )
    for n, name in enumerate(names):
        d.text(
            (x + 15, y + 123 + 19 * n),
            f"{['Base', 'More', 'Mix '][n]}  {r[name]}",
            font=font,
            fill="#007452" if r[name] == r["truth"] else "#b73933",
        )
sheet.save(out / "twelve.png")
print(rows)
