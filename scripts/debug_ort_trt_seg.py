"""Root-cause check for 'ORT TensorRT EP + quantized LRASPP gives mIoU 0.0'.

Runs a handful of VOC val images through several session configurations and compares each
against the ORT CUDA EP output of the same Q/DQ file (known good: 58.9 mIoU on the full set).
Run in the bench container:  scripts/dk.sh -- python scripts/debug_ort_trt_seg.py
"""
import collections
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from edgebench.data import voc

SRC = "artifacts/lraspp_mnv3.int8_entropy.onnx"
N = 8


def describe(path):
    m = onnx.load(path)
    init = {i.name: i for i in m.graph.initializer}
    dq = [n for n in m.graph.node if n.op_type == "DequantizeLinear"]
    kinds = collections.Counter()
    bias = []
    for n in dq:
        t = init.get(n.input[0])
        dt = onnx.TensorProto.DataType.Name(t.data_type) if t is not None else "activation"
        kinds[dt] += 1
        if t is not None and t.data_type == onnx.TensorProto.INT32:
            bias.append(n.name)
    return {"nodes": len(m.graph.node), "dq_by_input_type": dict(kinds), "int32_bias_dq": bias,
            "opset": m.opset_import[0].version}


def fold_int32_bias_dq(src, dst):
    """Replace every DequantizeLinear whose input is an INT32 initializer by its float value."""
    m = onnx.load(src)
    init = {i.name: i for i in m.graph.initializer}
    keep, n_folded = [], 0
    for n in m.graph.node:
        t = init.get(n.input[0]) if n.op_type == "DequantizeLinear" else None
        if t is not None and t.data_type == onnx.TensorProto.INT32:
            q = numpy_helper.to_array(t).astype(np.float64)
            scale = numpy_helper.to_array(init[n.input[1]]).astype(np.float64)
            zp = numpy_helper.to_array(init[n.input[2]]).astype(np.float64) if len(n.input) > 2 and n.input[2] else 0.0
            val = ((q - zp) * scale).astype(np.float32)
            m.graph.initializer.append(numpy_helper.from_array(val, name=n.output[0]))
            n_folded += 1
        else:
            keep.append(n)
    del m.graph.node[:]
    m.graph.node.extend(keep)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return n_folded


def session(path, kind, cache):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if kind == "cuda":
        prov = [("CUDAExecutionProvider", {"device_id": 0})]
    else:
        opts = {"device_id": 0, "trt_engine_cache_enable": True, "trt_engine_cache_path": cache,
                "trt_fp16_enable": True, "trt_int8_enable": True}
        prov = [("TensorrtExecutionProvider", opts)]
        if kind == "trt_fallback":
            prov += [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(path, so, providers=prov)


def placement(path, cache):
    """Node counts per EP for the TRT+fallback chain, from the profiling file."""
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.enable_profiling = True
    so.profile_file_prefix = str(Path(cache) / "prof")
    prov = [("TensorrtExecutionProvider", {"device_id": 0, "trt_engine_cache_enable": True, "trt_engine_cache_path": cache,
                                           "trt_fp16_enable": True, "trt_int8_enable": True}),
            ("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    s = ort.InferenceSession(path, so, providers=prov)
    x = voc.normalize(np.asarray(voc.load_eval()[0][0]))[None]
    s.run(None, {s.get_inputs()[0].name: x})
    ev = json.loads(Path(s.end_profiling()).read_text())
    c = collections.Counter()
    ops = collections.defaultdict(collections.Counter)
    for e in ev:
        a = e.get("args", {})
        if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
            c[a.get("provider")] += 1
            ops[a.get("provider")][a.get("op_name")] += 1
    return dict(c), {k: dict(v) for k, v in ops.items()}


def main():
    u8, masks, _ = voc.load_eval()
    xs = [voc.normalize(np.asarray(u8[i]))[None] for i in range(N)]
    tmp = tempfile.mkdtemp(prefix="orttrt_")
    folded = str(Path(tmp) / "lraspp_int8_biasfolded.onnx")
    info = {"source": describe(SRC), "n_bias_dq_folded": fold_int32_bias_dq(SRC, folded)}
    info["folded"] = describe(folded)
    out = {}
    for name, path, kind in (("cuda_ep", SRC, "cuda"), ("trt_ep_strict", SRC, "trt"), ("trt_ep_with_fallback", SRC, "trt_fallback"),
                             ("cuda_ep_biasfolded", folded, "cuda"), ("trt_ep_strict_biasfolded", folded, "trt")):
        cache = str(Path(tmp) / name)
        Path(cache).mkdir()
        try:
            s = session(path, kind, cache)
            ys = [s.run(None, {s.get_inputs()[0].name: x})[0] for x in xs]
            out[name] = {"ok": True, "providers": s.get_providers(), "y": ys}
        except Exception as e:
            out[name] = {"ok": False, "error": str(e).strip().splitlines()[-1][:300]}
        sys.stdout.flush()
    ref = out["cuda_ep"]["y"]
    res = {}
    for name, o in out.items():
        if not o["ok"]:
            res[name] = {"session": "FAILED", "error": o["error"]}
            continue
        conf = np.zeros((voc.NUM_CLASSES, voc.NUM_CLASSES), np.int64)
        for i, y in enumerate(o["y"]):
            conf += voc.confusion(y[0].argmax(0), np.asarray(masks[i]))
        res[name] = {"providers": o["providers"], "mIoU_%d_images" % N: round(voc.metrics(conf)["mIoU"] * 100, 2),
                     "max_abs_diff_vs_cuda_ep": float(max(np.abs(a - b).max() for a, b in zip(o["y"], ref))),
                     "argmax_agreement_vs_cuda_ep": float(np.mean([(a.argmax(1) == b.argmax(1)).mean() for a, b in zip(o["y"], ref)])),
                     "has_nan": bool(any(np.isnan(y).any() for y in o["y"])),
                     "out_min_max": [float(min(y.min() for y in o["y"])), float(max(y.max() for y in o["y"]))]}
    try:
        pc = str(Path(tmp) / "placement")
        Path(pc).mkdir()
        info["placement_trt_with_fallback"] = placement(SRC, pc)
    except Exception as e:
        info["placement_trt_with_fallback"] = "failed: " + str(e)[:200]
    full = {"info": info, "results": res, "onnxruntime": ort.__version__}
    Path("results/env/ort_trt_lraspp_debug.json").write_text(json.dumps(full, indent=1))
    print(json.dumps(full, indent=1))


if __name__ == "__main__":
    main()
