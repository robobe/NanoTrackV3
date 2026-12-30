"""ONNX inference with host feature tensors."""

from .base import Backend


class CPUBackend(Backend):
    def new_target(self):
        return self  # Host inference has no writable buffers to share.

    def features(self, tensor):
        return self.backbone.run([self.output_name], {self.input_name: tensor})[0]

    def run_head(self, template, search):
        return self.head.run([self.cls_name, self.loc_name],
                             {self.z_name: template, self.x_name: search})
