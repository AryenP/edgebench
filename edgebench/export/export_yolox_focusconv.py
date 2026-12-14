"""YOLOX-s with the Focus stem rewritten as a convolution (NPU-friendly variant).

Finding (results/raw/hub_profiles): on the Hexagon NPU the four STRIDED_SLICE ops that
implement YOLOX's Focus (space-to-depth) stem dominate the on-device profile. Focus is
exactly a fixed 2x2 stride-2 convolution with one-hot weights (3 -> 12 channels), so this
export swaps the slicing for that conv. The network function is unchanged: the script
checks the output against the original model before writing
artifacts/yolox_s_focusconv.fp32.onnx.
"""
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from edgebench.data import coco
from edgebench.export.export_yolox import load_model


class FocusConv(nn.Module):
    """Drop-in replacement for yolox.models.network_blocks.Focus."""

    def __init__(self, focus):
        super().__init__()
        self.s2d = nn.Conv2d(3, 12, kernel_size=2, stride=2, bias=False)
        w = torch.zeros(12, 3, 2, 2)
        # Focus concatenates (top_left, bot_left, top_right, bot_right) along channels.
        for g, (kh, kw) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
            for c in range(3):
                w[g * 3 + c, c, kh, kw] = 1.0
        self.s2d.weight = nn.Parameter(w, requires_grad=False)
        self.conv = focus.conv

    def forward(self, x):
        return self.conv(self.s2d(x))


def main():
    out = Path("artifacts/yolox_s_focusconv.fp32.onnx")
    ref = load_model()
    model = load_model()
    model.backbone.backbone.stem = FocusConv(model.backbone.backbone.stem)
    model.eval()
    ids = coco.read_split("eval")[:20]
    max_diff = 0.0
    for iid in ids:
        x = torch.from_numpy(coco.preproc(coco.load_image(iid))[0][None])
        with torch.no_grad():
            max_diff = max(max_diff, float((ref(x) - model(x)).abs().max()))
    assert max_diff < 1e-3, max_diff
    if not out.exists():
        torch.onnx.export(model, torch.randn(1, 3, 640, 640), str(out), input_names=["images"],
                          output_names=["output"], opset_version=17, dynamo=False)
        try:
            from onnxsim import simplify
            m, ok = simplify(onnx.load(str(out)))
            if ok:
                onnx.save(m, str(out))
        except Exception as e:
            print("onnxsim skipped:", e)
    ops = [n.op_type for n in onnx.load(str(out)).graph.node]
    res = {"model": "yolox_s_focusconv", "max_abs_diff_vs_original_torch": max_diff, "n_images": len(ids),
           "slice_ops_remaining": ops.count("Slice"), "n_nodes": len(ops)}
    Path("results/env/focusconv_equivalence.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
