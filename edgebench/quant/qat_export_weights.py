"""Export the QAT-trained LRASPP weights as a plain FP32 ONNX (no Q/DQ).

ModelOpt's PyTorch quantizers put Q/DQ only on conv inputs and weights. TensorRT builds a slow
engine from that placement (1.2-1.4 ms, slower than FP32). The ONNX-level quantizer used for every
other INT8 row places Q/DQ where TensorRT fuses them well (0.75-0.81 ms). So the QAT weights are
exported without quantizers and re-quantized with that same tool and calibration set:
quantization-aware *weights*, post-training *placement*.

Run in the edgebench:qat image: /opt/quant/bin/python -m edgebench.quant.qat_export_weights --variant full
Writes artifacts/lraspp_mnv3_qatw_<variant>.fp32.onnx and results/env/qat_weights_<variant>.json
"""
import argparse
import json
from pathlib import Path

import onnx
import torch
import torchvision

from edgebench.data import voc
from edgebench.quant.qat_seg import Wrap, fold_bn, miou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full", "sefp"], default="full")
    a = ap.parse_args()
    suffix = "int8_qat" if a.variant == "full" else "int8_qat_sefp"
    w = torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    m = Wrap(torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=w)).eval()
    fold_bn(m)
    sd = torch.load(f"artifacts/lraspp_mnv3.{suffix}.pth", map_location="cpu")
    own = m.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in keep]
    assert not missing, missing[:5]
    m.load_state_dict(keep)
    res = {"variant": a.variant, "tensors_loaded": len(keep), "quantizer_tensors_dropped": len(sd) - len(keep),
           "fp32_mIoU_of_qat_weights": miou(m.cuda())}
    m = m.cpu().eval()
    out = Path(f"artifacts/lraspp_mnv3_qatw_{a.variant}.fp32.onnx")
    torch.onnx.export(m, torch.randn(1, 3, *voc.HW), str(out), opset_version=17,
                      input_names=["input"], output_names=["logits"], dynamo=False)
    try:
        from onnxsim import simplify
        mm, ok = simplify(onnx.load(str(out)))
        if ok:
            onnx.save(mm, str(out))
    except Exception as e:
        print("onnxsim skipped:", e)
    res["onnx_nodes"] = len(onnx.load(str(out)).graph.node)
    Path(f"results/env/qat_weights_{a.variant}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
