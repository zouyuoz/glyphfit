from verify_int8 import *
from gd_spacing import render
from PIL import Image, ImageDraw, ImageFont
from collections import Counter
import base64, json, io, zipfile

dest = ROOT / "models/review40"
dest.mkdir(exist_ok=True)
words = vocabulary("test")
engines = [
    session(ROOT / "models" / name / "int8.onnx", 1) for name in names + ["ensemble"]
]
records = [
    r
    for r in csv.DictReader(open(ROOT / "models/cpu100k_errors.csv"))
    if r["model"] == "ensemble"
]
assert len(records) == 40


def classify(im):
    x = (np.asarray(im)[:, :, 0].astype(np.float32) - 2) / 253
    a, b, c = [s.run(None, {"image": x[None, None]})[0] for s in engines]
    return [
        "".join(chr(97 + n) for n in y.argmax(-1)[0]) for y in (a, b, (a + b) / 2, c)
    ]


def layers(w, d, j):
    v = list(zip(d["clockwise_deg"], [p * 4 / 3 for p in d["size_pt"]]))

    def mask(ids):
        return (
            render(
                "".join(w[k] for k in ids),
                [v[k] for k in ids],
                [d["x"][k] for k in ids],
            )[:, :, 0]
            > 128
        )

    a = mask([j])
    b = mask([k for k in range(4) if k != j])
    return a, b, (a & b).sum() / a.sum()


def uri(im):
    f = io.BytesIO()
    im.save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


sheet = Image.new("RGB", (840, 8 * 158 + 40), "#f3f6fa")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 17
)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 13)
draw.text(
    (24, 9),
    "ENSEMBLE    /    40 ERRORS                   TRUTH  >  PREDICTION",
    font=font,
    fill="#172840",
)
rows = []
cards = []
controls = []
for n, r in enumerate(records):
    idx = int(r["index"])
    rng = random.Random(f"independent-2026-{idx}")
    w = rng.choice(words)
    im, d = generate(w, rng)
    e, p, pred, c = classify(im)
    assert (w, pred, c) == (r["word"], r["predicted"], r["predicted"])
    (j,) = [k for k in range(4) if w[k] != pred[k]]
    a, b, ratio = layers(w, d, j)
    ref = []
    for k in range(20):
        cim, cd = generate(w, random.Random(f"control-{idx}-{k}"))
        if classify(cim)[2] == w:
            ref.append(layers(w, cd, j)[2])
    controls.extend(ref)
    color = np.full((100, 120, 3), [2, 108, 223], np.uint8)
    color[b] = [255, 255, 255]
    color[a] = [255, 216, 74]
    color[a & b] = [255, 95, 101]
    mask = Image.fromarray(color)
    file = f"{n + 1:02}_{idx}.png"
    im.save(dest / file)
    x = 24 + n % 5 * 168
    y = 40 + n // 5 * 158
    sheet.paste(im, (x, y + 19))
    draw.text((x, y), f"{n + 1:02}  /  {idx}", font=small, fill="#42566f")
    draw.text((x, y + 123), w + " > " + pred, font=font, fill="#172840")
    for offset in [j, 7 + j]:
        draw.text(
            (x + font.getlength("a" * offset), y + 123),
            (w + " > " + pred)[offset],
            font=font,
            fill="#c23028",
        )
    rows.append(
        dict(
            no=n + 1,
            index=idx,
            truth=w,
            prediction=pred,
            position=j + 1,
            letter=w[j],
            read_as=pred[j],
            previous=w[j - 1] if j else "",
            overlap=round(float(ratio), 5),
            control_mean=round(float(np.mean(ref)), 5),
            control_n=len(ref),
            extended=e,
            pruned=p,
            **{key: d[key] for key in ["x", "size_pt", "clockwise_deg"]},
        )
    )
    cards.append(
        dict(
            i=idx,
            w=w,
            p=pred,
            j=j,
            img=uri(im),
            mask=uri(mask),
            pct=round(ratio * 100, 1),
        )
    )
sheet.save(dest / "all.png")
with open(dest / "details.csv", "w") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
print(
    Counter(r["letter"] + ">" + r["read_as"] for r in rows),
    Counter(r["position"] for r in rows),
)
for sub in [
    rows,
    [r for r in rows if r["previous"] == "j"],
    [r for r in rows if {r["letter"], r["read_as"]} == set("il")],
]:
    print(
        len(sub),
        np.mean([r["overlap"] for r in sub]),
        np.mean([r["control_mean"] for r in sub]),
        sum(r["overlap"] > r["control_mean"] for r in sub),
    )
print(
    len(controls),
    sum(r["extended"] != r["truth"] and r["pruned"] != r["truth"] for r in rows),
)
print([(r["no"], r["overlap"]) for r in rows])
(dest / "review.html").write_text(
    (ROOT / "review_template.html").read_text().replace("CARDS_JSON", json.dumps(cards))
)
with zipfile.ZipFile(dest.parent / "review40.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(dest.iterdir()):
        z.write(f, f.name)
