from trio import *

with Pool(6, initializer=init) as pool:
    rows = pool.map(
        pilot,
        [
            (1, (w, "RGB", "imagenet", m), 2048)
            for w in [57, 58, 59]
            for m in ["BILINEAR", "LANCZOS"]
        ],
    )
save("final_validation.csv", rows)
opts = [
    None,
    max(rows, key=lambda r: r["correct"])["opt"],
    [200, "L", "standard", "BILINEAR"],
]
(out / "settings.json").write_text(json.dumps(opts))
print(opts)
