"""Select the inference backend from the active ONNX Runtime providers."""

import onnxruntime as ort

from .. import parameters as params
from .base import select_feature_device
from .cpu import CPUBackend
from .cuda import CUDABackend


def create_backend(backbone_path, head_path, *, providers, threads, cuda_graphs):
    providers = [params.CPU_PROVIDER] if providers is None else list(providers)
    if cuda_graphs:
        primary = providers[0] if providers else None
        if (primary if isinstance(primary, str) else primary[0] if primary else None) != params.CUDA_PROVIDER:
            raise ValueError('cuda_graphs requires CUDAExecutionProvider first')
        provider_options = {} if isinstance(primary, str) else dict(primary[1])
        provider_options['enable_cuda_graph'] = '1'
        providers[0] = (params.CUDA_PROVIDER, provider_options)
    elif any(not isinstance(p, str) and str(p[1].get('enable_cuda_graph', '0')) == '1' for p in providers):
        raise ValueError('Use cuda_graphs=True to enable graph-safe buffer management')
    requested = set(p if isinstance(p, str) else p[0] for p in providers)
    unavailable = requested - set(ort.get_available_providers())
    if unavailable or not providers:
        hint = " Select the GPU runtime with uv sync --no-group cpu --group gpu." if params.CUDA_PROVIDER in unavailable else ''
        raise ValueError(f"Unavailable providers: {unavailable}; available: {ort.get_available_providers()}.{hint}")
    if params.CUDA_PROVIDER in requested and hasattr(ort, 'preload_dlls'):
        # Load CUDA/cuDNN DLLs shipped by the NVIDIA pip packages on Windows.
        ort.preload_dlls()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    backbone = ort.InferenceSession(str(backbone_path), options, providers=providers)
    head = ort.InferenceSession(str(head_path), options, providers=providers)
    for name, session in (("Backbone", backbone), ("Head", head)):
        active = session.get_providers()
        print(f"{name} execution providers: {active}")
        if params.CUDA_PROVIDER in requested and params.CUDA_PROVIDER not in active:
            raise RuntimeError(f"{name}: CUDA failed to initialize; refusing silent CPU fallback. "
                               "Check the CUDA/cuDNN DLL error above and the GPU setup in README.md.")
    feature_device, device_id = select_feature_device(backbone, head)
    if feature_device == "cuda":
        backend = CUDABackend(backbone, head, device_id, backbone_path, options, providers, cuda_graphs)
    else:
        backend = CPUBackend(backbone, head, feature_device, device_id)

    print(f"Feature transport: {feature_device}:{device_id} "
          f"({'resident I/O bindings' if feature_device == 'cuda' else 'host NumPy'})")
    for label, session in (("Backbone", backbone), ("Head", head)):
        print(f"{label}:")
        for kind, values in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
            print(f"  {kind}")
            for value in values:
                print(f"    {value.name}: {value.shape} {value.type}")
    backend.validate_interfaces()
    return backend
