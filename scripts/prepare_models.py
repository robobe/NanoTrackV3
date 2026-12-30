"""One-time V3 download/preparation; requires onnx and onnxsim, not at runtime."""
from pathlib import Path
import hashlib
import json
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify

from nanotrack import parameters as params

if __package__:
    from . import dev_parameters as dev
else:
    import dev_parameters as dev


def main():
    root = Path(__file__).resolve().parents[1] / "src" / "nanotrack" / "models"
    root.mkdir(exist_ok=True)
    manifest = {"upstream_commit": dev.UPSTREAM_MODEL_COMMIT, "models": {}}
    options = ort.SessionOptions()
    options.intra_op_num_threads = params.ORT_THREADS
    rng = np.random.default_rng(dev.MODEL_PREPARATION_SEED)
    for kind in ("backbone", "head"):
        name = f"nanotrack_{kind}"
        raw = root.parents[2] / "models" / f"{name}.onnx"
        if not raw.exists():
            raw.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(f"{dev.UPSTREAM_MODEL_URL}/{name}.onnx", raw)
        model = onnx.load(raw)
        if kind == "backbone":
            # Fully convolutional graph: only spatial interface metadata changes.
            for value, labels in ((model.graph.input[0], ("height", "width")),
                                  (model.graph.output[0], ("feature_h", "feature_w"))):
                for dim, label in zip(value.type.tensor_type.shape.dim[2:], labels):
                    dim.dim_param = label
        baseline = ort.InferenceSession(model.SerializeToString(), options,
                                        providers=[params.CPU_PROVIDER])
        result, checked = simplify(model)
        if not checked:
            raise RuntimeError("ONNX simplifier validation failed")
        onnx.checker.check_model(result)
        prepared = ort.InferenceSession(result.SerializeToString(), options,
                                        providers=[params.CPU_PROVIDER])
        shapes = ([(params.TEMPLATE_INPUT_SHAPE,), (params.SEARCH_INPUT_SHAPE,)]
                  if kind == "backbone" else [(params.TEMPLATE_FEATURE_SHAPE, params.SEARCH_FEATURE_SHAPE)])
        for case in shapes:
            feeds = {v.name: rng.uniform(0, 255 if kind == "backbone" else 1, shape).astype(np.float32)
                     for v, shape in zip(baseline.get_inputs(), case)}
            for a, b in zip(baseline.run(None, feeds), prepared.run(None, feeds)):
                np.testing.assert_allclose(a, b, rtol=dev.MODEL_VALIDATION_RTOL, atol=dev.MODEL_VALIDATION_ATOL)
        destination = root / f"{name}_sim.onnx"
        onnx.save(result, destination)
        manifest["models"][destination.name] = {
            "source": f"{dev.UPSTREAM_MODEL_URL}/{name}.onnx",
            "source_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "prepared_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "change": "dynamic spatial metadata + simplification" if kind == "backbone" else "simplification",
        }
        print(f"Validated {destination.name}")
    (root / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
