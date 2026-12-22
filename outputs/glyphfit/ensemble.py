"""Combine two independent ONNX graphs with shared input and mean logits."""

from pathlib import Path
import numpy as np
import onnx
from onnx import compose, helper

root = Path(__file__).resolve().parent / "models"
out = root / "ensemble"
out.mkdir(exist_ok=True)
sources = [root / "small_pruned", root / "small_extended"]
checks = [np.load(folder / "check.npz") for folder in sources]
assert np.array_equal(checks[0]["image"], checks[1]["image"])
np.savez(
    out / "check.npz",
    image=checks[0]["image"],
    logits=(checks[0]["logits"] + checks[1]["logits"]) / 2,
)
for variant in ("int8", "model"):
    graphs = []
    for i, folder in enumerate(sources):
        model = onnx.load(folder / (variant + ".onnx"))
        graphs.append(compose.add_prefix(model, f"m{i}_").graph)
    m = onnx.load(sources[0] / (variant + ".onnx"))
    g = m.graph
    g.ClearField("node")
    g.ClearField("initializer")
    g.ClearField("value_info")
    for part in graphs:
        for node in part.node:
            for k, v in enumerate(node.input):
                if v == part.input[0].name:
                    node.input[k] = "image"
        g.node.extend(part.node)
        g.initializer.extend(part.initializer)
    g.node.append(
        helper.make_node("Mean", [p.output[0].name for p in graphs], ["logits"])
    )
    onnx.checker.check_model(m)
    onnx.save(m, out / (variant + ".onnx"))
