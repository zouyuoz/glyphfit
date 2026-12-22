"""Build a standalone two-branch INT8 ONNX with an averaged logits output."""

import onnx
from onnx import compose, helper
from pathlib import Path
import numpy as np
from evaluate_cpu import session, preprocess
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
models = root / "models"
out = models / "focus"
for mode in ["control", "mixed"]:
    sources = [models / f"small_{s}/int8.onnx" for s in ("pruned", mode)]
    model = onnx.load(sources[0])
    graph = model.graph
    for field in ["node", "initializer", "value_info"]:
        graph.ClearField(field)
    for i, path in enumerate(sources):
        part = compose.add_prefix(onnx.load(path), f"m{i}_").graph
        for node in part.node:
            for k, v in enumerate(node.input):
                if v == part.input[0].name:
                    node.input[k] = "image"
        graph.node.extend(part.node)
        graph.initializer.extend(part.initializer)
    graph.node.append(helper.make_node("Mean", ["m0_logits", "m1_logits"], ["logits"]))
    dst = out / f"{mode}.onnx"
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    x = preprocess(sorted((models / "review40").glob("*.png"))[:40])
    assert len(x) == 40
    expected = sum(session(path, 1).run(None, {"image": x})[0] for path in sources) / 2
    actual = session(dst, 1).run(None, {"image": x})[0]
    np.testing.assert_allclose(expected, actual, atol=1e-5)
    print(mode, dst.stat().st_size)
    with ZipFile(out / f"{mode}.zip", "w", ZIP_DEFLATED) as z:
        z.write(dst, "model.onnx")
        for name in ["predict.py", "requirements-cpu.txt"]:
            z.write(root / name, name)
        z.write(root / "size_study/examples/baxo/img_0001.png", "example.png")
