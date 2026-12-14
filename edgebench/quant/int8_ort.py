"""INT8 for the ORT CPU EP: ORT's own static quantizer, S8S8 QDQ, per-channel weights,
entropy calibration, symmetric activations and weights.

ORT's entropy (histogram) calibrator keeps every intermediate tensor of every image it is
handed in RAM before reducing them to histograms; all 500 YOLOX calibration images in one
call OOM-killed a 20 GB WSL VM (and 100 did too). Histograms merge across calls, so the
calibrator is fed the same images in chunks of 8 instead: same data, bounded memory.
"""
import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization import calibrate as _cal
from onnxruntime.quantization.shape_inference import quant_pre_process

CHUNK = 8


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


class _Chunk(CalibrationDataReader):
    def __init__(self, reader, k):
        self.reader, self.left = reader, k

    def get_next(self):
        if self.left <= 0:
            return None
        self.left -= 1
        return self.reader.get_next()


_orig_collect = _cal.HistogramCalibrater.collect_data


def _chunked_collect(self, data_reader):
    while data_reader.i < data_reader.n:
        _orig_collect(self, _Chunk(data_reader, CHUNK))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="artifacts/yolox_s.fp32.onnx")
    ap.add_argument("--calib", default="artifacts/calib_yolox.npy")
    ap.add_argument("--out", default="artifacts/yolox_s.int8_ort.onnx")
    ap.add_argument("--input-name", default="images")
    ap.add_argument("--n", type=int, default=500)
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
    _cal.HistogramCalibrater.collect_data = _chunked_collect
    reader = Reader(a.calib, a.input_name, a.n)
    quantize_static(pre, a.out, reader, quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Entropy, nodes_to_exclude=exclude,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    Path(pre).unlink(missing_ok=True)
    print("wrote", a.out, "calibration images:", reader.i)


if __name__ == "__main__":
    main()
