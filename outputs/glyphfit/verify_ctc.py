"""Run in the Python 3.11 CPU environment. No PyTorch dependency."""

import argparse
import io
import json
from pathlib import Path
from importlib.metadata import version

import ddddocr
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from ctc_common import decode, preprocess


class Capture:
    """Forward to ddddocr's actual ORT session and inspect both boundaries."""

    def __init__(self, session):
        self.session = session

    def run(self, outputs, inputs):
        self.image = inputs["input1"]
        result = self.session.run(outputs, inputs)
        self.ids = result[0]
        return result


def verify(folder, images):
    assert version("ddddocr") == "1.5.6"
    path = str(folder / "custom.onnx")
    meta = folder / "charsets.json"
    cfg = json.loads(meta.read_text())
    charset = cfg["charset"]
    assert decode([0, 1, 1, 0, 1, 2, 2, 0], charset) == "aab"
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (inp,) = session.get_inputs()
    (out,) = session.get_outputs()
    print(
        "ORT",
        ort.__version__,
        inp.name,
        inp.shape,
        inp.type,
        out.name,
        out.shape,
        out.type,
    )
    assert (inp.name, inp.type, out.name, out.type) == (
        "input1",
        "tensor(float)",
        "output",
        "tensor(int64)",
    )
    # Tiny-XS uses four classifiers and inserts blanks after ArgMax.
    tiny = out.shape[1] == 7 and cfg["image"] == [120, 100]
    classes = len(charset) - int(tiny)
    # Add pre-ArgMax scores to an in-memory copy only. The deployed graph stays unchanged.
    graph = onnx.load(path)
    (argmax,) = [n for n in graph.graph.node if n.op_type == "ArgMax"]
    scores = argmax.input[0]
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(
            scores, onnx.TensorProto.FLOAT, [None, None, classes]
        )
    )
    debug = ort.InferenceSession(
        graph.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    reader = ddddocr.DdddOcr(
        show_ad=False, import_onnx_path=path, charsets_path=str(meta)
    )
    capture = Capture(reader._DdddOcr__ort_session)
    reader._DdddOcr__ort_session = capture
    probes = [folder / f"probe{i}.png" for i in range(3)]
    batch = []
    for i, p in enumerate(probes + images):
        raw = p.read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            x = preprocess(image, *cfg["image"])[None]
        ids = session.run(["output"], {"input1": x})[0]
        assert ids.shape == (1, 7 if tiny else x.shape[3] // 4) and ids.dtype == np.int64
        if tiny:
            assert (ids[:, 1::2] == 0).all() and (ids[:, ::2] > 0).all()
        text = decode(ids[0], charset)
        actual = reader.classification(raw)
        np.testing.assert_array_equal(capture.image, x)
        np.testing.assert_array_equal(capture.ids, ids)
        assert text == actual
        if i < 3:
            with np.load(p.with_suffix(".npz")) as ref:
                np.testing.assert_array_equal(ref["image"], x)
                np.testing.assert_array_equal(ref["ids"], ids)
                logits = debug.run([scores], {"input1": x})[0]
                if tiny:
                    np.testing.assert_array_equal(ids[:, ::2], logits.argmax(-1) + 1)
                np.testing.assert_allclose(logits, ref["logits"], rtol=1e-4, atol=1e-5)
                print("max logits delta:", abs(logits - ref["logits"]).max())
            if i < 2:
                batch.append((x, ids))
        print(
            p.name, x.shape, ids.shape, "IDs:", np.unique(ids), "decoded:", repr(text)
        )
    ids = session.run(None, {"input1": np.concatenate([x for x, _ in batch])})[0]
    np.testing.assert_array_equal(ids, np.concatenate([y for _, y in batch]))
    # Exercise the real ddddocr postprocessor even when the smoke model returns blanks.
    capture.run = lambda *_: [np.array([[0, 1, 1, 0, 1, 2, 2, 0]], dtype=np.int64)]
    assert reader.classification(probes[0].read_bytes()) == "aab"
    print(
        "PASS: PyTorch probes, ORT, ddddocr inputs/IDs/text, batch=2, repeated letters"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("images", type=Path, nargs="*")
    args = parser.parse_args()
    verify(args.folder, args.images)
