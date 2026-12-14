"""Fallback segmentation model: torchvision LRASPP-MobileNetV3-Large (BSD-3,
COCO_WITH_VOC_LABELS_V1 weights). Static 1x3x520x520 FP32 ONNX, opset 17,
input "input", output "logits". Also runs gate G1 (ONNX vs PyTorch on 50 val images)
and builds the VOC eval/calibration caches.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision

from edgebench.data import voc


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)["out"]


def main():
    out = Path("artifacts/lraspp_mnv3.fp32.onnx")
    w = torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    model = Wrap(torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=w)).eval()
    if not out.exists():
        torch.onnx.export(model, torch.randn(1, 3, *voc.HW), str(out), opset_version=17,
                          input_names=["input"], output_names=["logits"], dynamo=False)
        try:
            from onnxsim import simplify
            m, ok = simplify(onnx.load(str(out)))
            if ok:
                onnx.save(m, str(out))
        except Exception as e:
            print("onnxsim skipped:", e)
        onnx.checker.check_model(str(out))
    voc.build_caches()
    u8, _, _ = voc.load_eval()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    max_diff, agree = 0.0, 1.0
    for i in range(50):
        x = voc.normalize(np.asarray(u8[i]))[None]
        with torch.no_grad():
            pt = model(torch.from_numpy(x)).numpy()
        ox = sess.run(None, {"input": x})[0]
        max_diff = max(max_diff, float(np.abs(pt - ox).max()))
        agree = min(agree, float((pt.argmax(1) == ox.argmax(1)).mean()))
    res = {"gate": "G1", "model": "lraspp_mnv3", "n_images": 50, "max_abs_diff": max_diff,
           "min_argmax_agreement": agree, "passed": bool(max_diff < 1e-3 and agree > 0.9999),
           "torch": torch.__version__, "torchvision": torchvision.__version__, "weights": str(w)}
    Path("results/env/gate_g1_lraspp_mnv3.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
