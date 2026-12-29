# Build and install NanoTrack V3

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the build from the repository root. CPU tracking supports Python 3.10 and later. Use Python 3.11 or later for CUDA, with a driver compatible with the pinned CUDA 13 ONNX Runtime.

## Build the tracker wheel

```sh
uv build --wheel --package nanotrack-v3
```

In VS Code, choose **Tasks: Run Build Task**, then **Build NanoTrack Wheel**. Select `nanotrack-v3` for the tracker and bundled models or `nanotrack-tools` for the camera app and evaluator. Both wheels are written to `dist/`. The tools wheel requires the tracker wheel and a CPU or CUDA runtime. Inspect the tracker archive with:

```sh
uv run --no-sync python -m zipfile -l dist/nanotrack_v3-0.1.0-py3-none-any.whl
```

## Install the wheel

Outside the checkout, create and activate a fresh virtual environment with `uv venv --python 3.11`. Substitute the path and version of the wheel you built. For CPU, run:

```sh
uv pip install '/path/to/nanotrack_v3-0.1.0-py3-none-any.whl[cpu]'
```

For CUDA, use the GPU extra in a separate environment:

```sh
uv pip install '/path/to/nanotrack_v3-0.1.0-py3-none-any.whl[gpu]'
```

Choose one runtime extra per environment. The bundled models are loaded automatically:

```python
from nanotrack import NanoTrackORT

tracker = NanoTrackORT()
# frame and next_frame are uint8 BGR images
tracker.init(frame, (x, y, width, height))
success, bbox, confidence = tracker.update(next_frame)
```

To run inference on CUDA, pass `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` to `NanoTrackORT`.

## Install the checkout with developer tools

`uv sync --locked` installs the tracker with CPU ONNX Runtime. Install the optional camera and Purdue evaluation commands with:

```sh
uv sync --locked --group dev
uv run --group dev nanotrack --source 0
uv run --group dev nanotrack-evaluate --clips 1
uv run --group dev python -m unittest discover -v
```

For CUDA in the checkout, add `--no-group cpu --group gpu` to the sync and run commands. Prepare the evaluation data using the [Purdue dataset setup guide](prepare-purdue-dataset.md).

In VS Code, open **Tasks: Run Task** and choose **Run nanotrack (CUDA)** or **Run nanotrack-evaluate (CUDA)**. These tasks select the GPU dependency group and request CUDA first. The tasks without the CUDA suffix use CPU.
