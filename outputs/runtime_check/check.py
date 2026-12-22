"""Check the Python and CPU runtime with a self-contained arithmetic graph."""
import json
import platform
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort


def check():
    if sys.version_info[:2] != (3, 11) or ort.__version__ != '1.23.1':
        raise RuntimeError('Expected Python 3.11 and ONNX Runtime 1.23.1')
    provider = 'CPUExecutionProvider'
    if provider not in ort.get_available_providers():
        raise RuntimeError('CPUExecutionProvider is unavailable')
    x, y = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [None, 3])
            for n in ['x', 'y']]
    graph = helper.make_graph([helper.make_node('Add', ['x', 'x'], ['y'])],
                              'double', [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)],
                              ir_version=9)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=[provider])
    if session.get_providers() != [provider]:
        raise RuntimeError(session.get_providers())
    for n in (1, 8):
        data = np.arange(n*3, dtype=np.float32).reshape(n, 3) - 2
        np.testing.assert_array_equal(session.run(None, {'x': data})[0], data*2)
    return dict(os=platform.system(), arch=platform.machine(), python=platform.python_version(),
                runtime=ort.__version__, providers=session.get_providers(),
                test='Add, batch 1 and 8', status='passed')


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
