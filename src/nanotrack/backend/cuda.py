"""CUDA-resident features, I/O bindings, and graph replay."""

from copy import copy
import weakref

import numpy as np
import onnxruntime as ort

from .. import parameters as params
from .base import Backend, select_feature_device


class _GraphPool:
    """Retain captured addresses and recycle slots after targets are discarded."""
    def __init__(self):
        self.slots, self.free = [], []

    def acquire(self):
        if self.free:
            return self.free.pop()
        options = ort.RunOptions()
        options.add_run_config_entry('gpu_graph_id', str(len(self.slots)))
        slot = dict(backbone={}, head=None, options=options)
        self.slots.append(slot)
        return slot

    def release(self, slot):
        self.free.append(slot)


class CUDABackend(Backend):
    def __init__(self, backbone, head, device_id, backbone_path, options, providers, cuda_graphs):
        super().__init__(backbone, head, "cuda", device_id)
        # Separate sessions avoid rebuilding convolution state when crop size changes.
        self.template_backbone = ort.InferenceSession(str(backbone_path), options, providers=providers)
        select_feature_device(self.template_backbone, backbone)
        print(f"Template backbone execution providers: {self.template_backbone.get_providers()}")
        self.cuda_graphs = cuda_graphs
        self._graph_pool = _GraphPool() if cuda_graphs else None
        self._reset_buffers()
        if cuda_graphs:
            print("CUDA Graphs: enabled (reusable per-target capture slots)")

    def new_target(self):
        target = copy(self)
        target._reset_buffers()
        return target

    def _reset_buffers(self):
        self._backbone_buffers = {}
        self._head_buffers = None
        self._graph_slot = None
        if self.cuda_graphs:
            self._attach_graph_slot()

    def _attach_graph_slot(self):
        self._graph_slot = self._graph_pool.acquire()
        self._backbone_buffers = self._graph_slot['backbone']
        self._head_buffers = self._graph_slot['head']
        # Neither the slot nor this callback owns the backend itself.
        weakref.finalize(self, self._graph_pool.release, self._graph_slot)

    def features(self, tensor):
        shape = tuple(tensor.shape)
        if shape not in (params.TEMPLATE_INPUT_SHAPE, params.SEARCH_INPUT_SHAPE):
            raise ValueError(f"Unsupported V3 backbone input shape: {shape}")
        session = self.template_backbone if shape[-1] == params.TEMPLATE_SIZE else self.backbone
        if shape not in self._backbone_buffers:
            side = params.TEMPLATE_FEATURE_SIZE if shape[-1] == params.TEMPLATE_SIZE else params.SEARCH_FEATURE_SIZE
            device_input = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, self.feature_device, self.device_id)
            features = ort.OrtValue.ortvalue_from_shape_and_type((1, params.FEATURE_CHANNELS, side, side), np.float32, self.feature_device, self.device_id)
            binding = session.io_binding()
            binding.bind_ortvalue_input(self.input_name, device_input)
            binding.bind_ortvalue_output(self.output_name, features)
            self._backbone_buffers[shape] = (device_input, features, binding)
        device_input, features, binding = self._backbone_buffers[shape]
        device_input.update_inplace(tensor)  # One crop upload; stable device allocation.
        binding.synchronize_inputs()
        if self.cuda_graphs:
            session.run_with_iobinding(binding, self._graph_slot['options'])
        else:
            session.run_with_iobinding(binding)
        binding.synchronize_outputs()  # Head may execute on a different session stream.
        return features

    def run_head(self, template, search):
        if self._head_buffers is None:
            binding = self.head.io_binding()
            # Only final small logits/distances are needed on CPU for postprocessing.
            arrays = [np.empty(params.CLASSIFICATION_SHAPE, np.float32), np.empty(params.REGRESSION_SHAPE, np.float32)]
            host_values = ([ort.OrtValue.ortvalue_from_shape_and_type(a.shape, np.float32, 'cuda', self.device_id)
                            for a in arrays] if self.cuda_graphs else
                           [ort.OrtValue.ortvalue_from_numpy(a) for a in arrays])
            for name, value in zip((self.cls_name, self.loc_name), host_values):
                binding.bind_ortvalue_output(name, value)
            self._head_buffers = binding, arrays, host_values
            if self.cuda_graphs:
                self._graph_slot['head'] = self._head_buffers
        binding, arrays, values = self._head_buffers
        binding.bind_ortvalue_input(self.z_name, template)
        binding.bind_ortvalue_input(self.x_name, search)
        binding.synchronize_inputs()
        if self.cuda_graphs:
            expected = (self._backbone_buffers[params.TEMPLATE_INPUT_SHAPE][1], self._backbone_buffers[params.SEARCH_INPUT_SHAPE][1])
            if (template.data_ptr(), search.data_ptr()) != tuple(v.data_ptr() for v in expected):
                raise ValueError('CUDA Graph head inputs must use this target\'s fixed feature buffers')
            self.head.run_with_iobinding(binding, self._graph_slot['options'])
        else:
            self.head.run_with_iobinding(binding)
        binding.synchronize_outputs()
        if self.cuda_graphs:
            for array, value in zip(arrays, values):
                np.copyto(array, value.numpy())
        return arrays  # Per-target reusable arrays; consumed before the next update.
