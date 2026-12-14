"""Export YOLOX-s to static-batch FP32 ONNX (opset 17). Decode + NMS stay outside the graph.

Equivalent to YOLOX tools/export_onnx.py (which calls the removed torch.onnx._export
on current PyTorch): same SiLU replacement, decode_in_inference=False, input "images",
output "output".
"""
import argparse
from pathlib import Path

import onnx
import torch
from torch import nn


def load_model(ckpt="weights/yolox_s.pth"):
    from yolox.exp import get_exp
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module
    exp = get_exp(None, "yolox-s")
    model = exp.get_model()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    model.eval()
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = False
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/yolox_s.pth")
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    Path(a.art).mkdir(exist_ok=True)
    model = None
    for b in a.batches:
        out = Path(a.art) / ("yolox_s.fp32.onnx" if b == 1 else f"yolox_s.fp32.b{b}.onnx")
        if out.exists():
            print("skip", out)
            continue
        model = model or load_model(a.ckpt)
        dummy = torch.randn(b, 3, 640, 640)
        torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["output"],
                          opset_version=a.opset, dynamo=False, do_constant_folding=True)
        try:
            from onnxsim import simplify
            m, ok = simplify(onnx.load(str(out)))
            if ok:
                onnx.save(m, str(out))
        except Exception as e:  # onnxsim is optional
            print("onnxsim skipped:", e)
        onnx.checker.check_model(str(out))
        print("exported", out)


if __name__ == "__main__":
    main()
