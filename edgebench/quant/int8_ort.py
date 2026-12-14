"""INT8 for the ORT CPU EP: ORT's own static quantizer, S8S8 QDQ, per-channel weights,
entropy calibration, symmetric activations and weights."""
import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process


class Reader(CalibrationDataReader):
    def __init__(self, npy, input_name, n):
        self.arr = np.load(npy, mmap_mode="r")
        self.name, self.i, self.n = input_name, 0, min(n, self.arr.shape[0])

    def get_next(self):
        if self.i >= self.n:
            return None
        x = np.ascontiguousarray(self.arr[self.i:self.i + 1]).astype(np.float32)
        self.i += 1
        return {self.name: x}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="artifacts/yolox_s.fp32.onnx")
    ap.add_argument("--calib", default="artifacts/calib_yolox.npy")
    ap.add_argument("--out", default="artifacts/yolox_s.int8_ort.onnx")
    ap.add_argument("--input-name", default="images")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--exclude-prefix", default="", help="node-name prefix kept in float")
    a = ap.parse_args()
    if Path(a.out).exists():
        print("skip", a.out)
        return
    pre = a.out + ".pre.onnx"
    quant_pre_process(a.onnx, pre, skip_symbolic_shape=True)  # static shapes: ONNX shape inference suffices
    exclude = []
    if a.exclude_prefix:
        import onnx
        exclude = [n.name for n in onnx.load(pre).graph.node if n.name.startswith(a.exclude_prefix)]
    # ORT entropy calibration keeps every intermediate tensor of every calibration image in RAM
    # (500 images of YOLOX-s OOM-killed a 20 GB WSL VM), so it uses the first 100 calibration images.
    quantize_static(pre, a.out, Reader(a.calib, a.input_name, a.n), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Entropy, nodes_to_exclude=exclude,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    Path(pre).unlink(missing_ok=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
