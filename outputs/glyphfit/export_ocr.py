import sys

import numpy as np
import onnx
from PIL import Image

from train_ocr import ROOT, net, t


def export(folder):
    model = net(folder.name.split("_")[0])
    model.load_state_dict(
        t.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    x = t.tensor(
        np.stack(
            [
                np.array(Image.open(p).convert("RGB"))[:, :, 0]
                for p in sorted((ROOT / "targets").glob("*/*.png"))[:32]
            ]
        )
    )[:, None]
    x = (x.float() - 2) / 253
    path = folder / "model.onnx"
    t.onnx.export(
        model,
        x[:1],
        str(path),
        opset_version=18,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    with t.no_grad():
        np.savez(folder / "check.npz", image=x.numpy(), logits=model(x).numpy())
    print(path, path.stat().st_size)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        export(ROOT / "models" / name)
