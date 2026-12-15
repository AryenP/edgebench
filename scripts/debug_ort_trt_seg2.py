"""Second step of the ORT TensorRT EP + quantized LRASPP investigation.

Step 1 (debug_ort_trt_seg.py) showed: the ONNX file has no bias Q/DQ nodes (biases are float
initializers), yet the TensorRT parser inside ORT rejects 46 nodes named '<conv>_bias_dq'
(doc_string 'Bias DQ node'), which then run on the CPU EP, splitting the model into 47 TensorRT
subgraphs whose combined output is NaN.

So something inside ORT creates those nodes. This script checks whether it is ORT's graph
optimizer, by running the strict (no CPU fallback) TensorRT EP session at each optimisation level.
Run in the bench container:  scripts/dk.sh -- python scripts/debug_ort_trt_seg2.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

from edgebench.data import voc

SRC = "artifacts/lraspp_mnv3.int8_entropy.onnx"
N = 8
LEVELS = {"disable_all": ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
          "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "all (default)": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}


def run(xs, level, strict, tmp, name):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = level
    cache = str(Path(tmp) / name)
    Path(cache).mkdir()
    prov = [("TensorrtExecutionProvider", {"device_id": 0, "trt_engine_cache_enable": True, "trt_engine_cache_path": cache,
                                           "trt_fp16_enable": True, "trt_int8_enable": True})]
    if strict:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    else:
        prov += [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    s = ort.InferenceSession(SRC, so, providers=prov)
    return [s.run(None, {s.get_inputs()[0].name: x})[0] for x in xs]


def main():
    u8, masks, _ = voc.load_eval()
    xs = [voc.normalize(np.asarray(u8[i]))[None] for i in range(N)]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref_s = ort.InferenceSession(SRC, so, providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"])
    ref = [ref_s.run(None, {ref_s.get_inputs()[0].name: x})[0] for x in xs]
    tmp = tempfile.mkdtemp(prefix="orttrt2_")
    res = {}
    for lname, level in LEVELS.items():
        key = f"trt_ep_strict.opt={lname}"
        try:
            ys = run(xs, level, True, tmp, key.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "_"))
            conf = np.zeros((voc.NUM_CLASSES, voc.NUM_CLASSES), np.int64)
            for i, y in enumerate(ys):
                conf += voc.confusion(y[0].argmax(0), np.asarray(masks[i]))
            res[key] = {"session": "ok (all nodes on TensorRT)", "mIoU_%d_images" % N: round(voc.metrics(conf)["mIoU"] * 100, 2),
                        "has_nan": bool(any(np.isnan(y).any() for y in ys)),
                        "argmax_agreement_vs_cuda_ep": float(np.mean([(a.argmax(1) == b.argmax(1)).mean() for a, b in zip(ys, ref)]))}
        except Exception as e:
            res[key] = {"session": "FAILED", "error": str(e).strip().splitlines()[-1][:200]}
        print(key, res[key], flush=True)
    p = Path("results/env/ort_trt_lraspp_debug.json")
    full = json.loads(p.read_text()) if p.exists() else {}
    full["by_graph_optimization_level"] = res
    p.write_text(json.dumps(full, indent=1))


if __name__ == "__main__":
    main()
