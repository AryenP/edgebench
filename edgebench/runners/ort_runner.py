"""ONNX Runtime runner with an EP argument: trt | cuda | cpu.

GPU EPs use IO binding with device-resident inputs/outputs for S1, and CPU-side
tensors (so ORT does the copies) for S2. CPU fallback is disabled for GPU EPs and
any node not assigned to the requested EP is reported.
"""
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

EP_NAMES = {"trt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}


def physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count()
    except ImportError:
        return os.cpu_count()


class OrtRunner:
    def __init__(self, onnx_path, ep, precision="fp32", cache_dir="artifacts/ort_trt_cache", threads=None):
        self.ep = ep
        self.name = f"ort_{ep}"
        self.version = ort.__version__
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.threads = None
        # ORT's own graph optimizer (level "basic" and above) rewrites Q/DQ graphs before the TensorRT EP
        # sees them: it adds int32 '<conv>_bias_dq' DequantizeLinear nodes that the TensorRT parser
        # rejects, so they fall back to the CPU EP and split the model into dozens of subgraphs
        # (results/env/ort_trt_lraspp_debug.json). EDGEBENCH_ORT_DISABLE_OPT=1 hands TensorRT the
        # file untouched; rows measured this way carry the variant suffix "_noopt".
        self.no_opt = os.environ.get("EDGEBENCH_ORT_DISABLE_OPT") == "1"
        if self.no_opt:
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if ep == "trt":
            cdir = Path(cache_dir) / f"{Path(onnx_path).stem}.{precision}{'.noopt' if self.no_opt else ''}"
            cdir.mkdir(parents=True, exist_ok=True)
            opts = {"device_id": 0, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cdir),
                    "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cdir),
                    "trt_fp16_enable": precision in ("fp16", "int8"),
                    "trt_int8_enable": precision == "int8"}  # Q/DQ model: never a calibration table
            providers = [("TensorrtExecutionProvider", opts)]
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        elif ep == "cuda":
            providers = [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "EXHAUSTIVE"})]
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        else:
            self.threads = threads or physical_cores()
            so.intra_op_num_threads = self.threads
            providers = ["CPUExecutionProvider"]
        self.fallback_note = "ort_graph_optimization=disabled" if self.no_opt else ""
        try:
            self.sess = ort.InferenceSession(str(onnx_path), so, providers=providers)
        except Exception as e:
            if ep == "cpu":
                raise
            # Some nodes could not be placed on the requested EP: retry with fallback and record it.
            so2 = ort.SessionOptions()
            so2.log_severity_level = 3
            chain = providers + ([("CUDAExecutionProvider", {"device_id": 0})] if ep == "trt" else []) + ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(onnx_path), so2, providers=chain)
            self.fallback_note = f"cpu_ep_fallback_needed: {str(e)[:160]}"
        got = self.sess.get_providers()
        assert got[0] == EP_NAMES[ep], f"requested {ep} but session providers are {got}"
        i, o = self.sess.get_inputs()[0], self.sess.get_outputs()[0]
        self.iname, self.oname = i.name, o.name
        self.input_shape = tuple(i.shape)
        self.in_dtype = np.float16 if "float16" in i.type else np.float32
        self.io = None
        self._x = None

    def infer(self, x):
        return self.sess.run([self.oname], {self.iname: x.astype(self.in_dtype, copy=False)})[0].astype(np.float32)

    def load_input(self, x):
        self._x = np.ascontiguousarray(x.astype(self.in_dtype, copy=False))
        self.io = self.sess.io_binding()
        if self.ep == "cpu":
            self.io.bind_cpu_input(self.iname, self._x)
            self.io.bind_output(self.oname, "cpu")
        else:
            self._xv = ort.OrtValue.ortvalue_from_numpy(self._x, "cuda", 0)
            self.io.bind_ortvalue_input(self.iname, self._xv)
            self.io.bind_output(self.oname, "cuda", 0)
        self.io2 = self.sess.io_binding()
        self.io2.bind_cpu_input(self.iname, self._x)
        self.io2.bind_output(self.oname, "cpu")

    def time_s1(self):
        t0 = time.perf_counter()
        self.sess.run_with_iobinding(self.io)
        self.io.synchronize_outputs()
        return (time.perf_counter() - t0) * 1e3

    def time_s2(self):
        t0 = time.perf_counter()
        self.sess.run_with_iobinding(self.io2)
        self.io2.synchronize_outputs()
        return (time.perf_counter() - t0) * 1e3

    def close(self):
        del self.sess
