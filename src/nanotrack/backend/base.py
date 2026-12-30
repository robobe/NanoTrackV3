"""Common ONNX session metadata and inference interface."""

from abc import ABC, abstractmethod

import numpy as np
import onnxruntime as ort

from .. import parameters as params


def select_feature_device(backbone, head):
    """Honor active provider precedence and configured device IDs.

    CUDA/TensorRT use public CUDA OrtValues. Other EPs retain ORT-managed
    host transfers; do not incorrectly label DirectML/OpenVINO memory CUDA.
    """
    devices = []
    for session in (backbone, head):
        primary = session.get_providers()[0]
        if primary in (params.CUDA_PROVIDER, params.TENSORRT_PROVIDER):
            options = session.get_provider_options().get(primary, {})
            devices.append(('cuda', int(options.get('device_id', 0))))
        else:
            devices.append(('cpu', 0))
    if devices[0] != devices[1]:
        raise ValueError(f"Backbone/head must use the same feature device: {devices}")
    return devices[0]


class Backend(ABC):
    def __init__(self, backbone, head, feature_device, device_id):
        self.backbone = self.template_backbone = backbone
        self.head = head
        self.feature_device = feature_device
        self.device_id = device_id

    @abstractmethod
    def features(self, tensor):
        """Encode a template or search crop."""

    @abstractmethod
    def run_head(self, template, search):
        """Return classification and distance maps on the host."""

    @abstractmethod
    def new_target(self):
        """Return inference state for an independent target sharing sessions."""

    def validate_interfaces(self):
        bi, bo = self.backbone.get_inputs(), self.backbone.get_outputs()
        hi, ho = self.head.get_inputs(), self.head.get_outputs()
        def matches(value, shape):
            return value.type == "tensor(float)" and len(value.shape) == len(shape) and all(
                expected is None or actual == expected for actual, expected in zip(value.shape, shape))
        if (len(bi) != 1 or len(bo) != 1
                or not matches(bi[0], [1, params.IMAGE_CHANNELS, None, None])
                or not matches(bo[0], [1, params.FEATURE_CHANNELS, None, None])):
            raise ValueError("Expected V3 float32 NCHW backbone with 96 output channels")
        if any(isinstance(d, int) for d in bi[0].shape[2:]):
            raise ValueError("Backbone must accept BOTH 127 and 255 spatial sizes. Run prepare_models.py.")
        if len(hi) != 2 or len(ho) != 2:
            raise ValueError("Expected two head inputs and two outputs")
        def resolve(values, shape):
            found = [v.name for v in values if matches(v, shape)]
            if len(found) != 1:
                raise ValueError(f"Missing/ambiguous V3 tensor {shape}")
            return found[0]
        self.z_name = resolve(hi, params.TEMPLATE_FEATURE_SHAPE)
        self.x_name = resolve(hi, params.SEARCH_FEATURE_SHAPE)
        self.cls_name = resolve(ho, params.CLASSIFICATION_SHAPE)
        self.loc_name = resolve(ho, params.REGRESSION_SHAPE)
        self.input_name, self.output_name = bi[0].name, bo[0].name
        features = []
        for side, expected in ((params.TEMPLATE_SIZE, params.TEMPLATE_FEATURE_SIZE),
                               (params.SEARCH_SIZE, params.SEARCH_FEATURE_SIZE)):
            result = self.features(np.zeros((1, params.IMAGE_CHANNELS, side, side), np.float32))
            # A one-time startup readback validates actual tensors; updates never
            # copy backbone features to the host on the device-resident path.
            observed = result.numpy() if isinstance(result, ort.OrtValue) else result
            if observed.shape != (1, params.FEATURE_CHANNELS, expected, expected) or not np.isfinite(observed).all():
                raise ValueError(f"Invalid runtime backbone output for {side}: {observed.shape}")
            features.append(result)
        cls, loc = self.run_head(*features)
        if (cls.shape != params.CLASSIFICATION_SHAPE or loc.shape != params.REGRESSION_SHAPE
                or not np.isfinite(cls).all() or not np.isfinite(loc).all() or np.any(loc <= 0)):
            raise ValueError("Head runtime outputs do not match V3 logits and positive LTRB distances")
