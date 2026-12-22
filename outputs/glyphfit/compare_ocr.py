"""Larger independent synthetic draw for all saved FP32 checkpoints."""

import csv

import torch

from train_ocr import ROOT, Data, DataLoader, load, net


@torch.inference_mode()
def main():
    models = {}
    for path in sorted((ROOT / "models").glob("*/best.pt")):
        name = path.parent.name
        model = net(name.split("_")[0])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[name] = model.cuda().to(memory_format=torch.channels_last).eval()
    ds = Data(100000, "test", seed=809)
    loader = DataLoader(ds, batch_size=256, num_workers=8, pin_memory=True)
    output = {name: [] for name in models}
    output["ensemble"] = []
    (ROOT / "models/ensemble").mkdir(exist_ok=True)
    truth = []
    for x, y in loader:
        x = load(x)
        truth.append(y)
        logits = {name: model(x) for name, model in models.items()}
        logits["ensemble"] = (logits["small_pruned"] + logits["small_extended"]) / 2
        for name, tensor in logits.items():
            output[name].append(tensor.argmax(-1))
    y = torch.cat(truth)

    def decode(row):
        return "".join(chr(97 + i) for i in row.tolist())

    rows = []
    for name, parts in output.items():
        pred = torch.cat(parts).cpu()
        correct = pred == y
        ids = (~correct.all(1)).nonzero().flatten().tolist()
        with (ROOT / "models" / name / "gpu_errors.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["sample", "truth", "prediction"])
            for i in ids:
                w.writerow([i, decode(y[i]), decode(pred[i])])
        row = dict(
            name=name,
            n=len(ds),
            errors=len(ids),
            char_errors=int((~correct).sum()),
            exact=1 - len(ids) / len(ds),
        )
        rows.append(row)
        print(row)
    with (ROOT / "models/gpu100k.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
