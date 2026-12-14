"""Latency benchmark for one configuration in one fresh process.

Protocol (docs/METHOD.md): warm-up >= 2 s and >= 200 iterations, then N timed
iterations; every per-iteration time saved to results/raw/*.npy; one JSON row
per scope written to results/raw/rows/. The driver repeats this 3x in fresh
processes; the report takes the median of the three p50s.

Scopes: S1 = model compute, device-resident tensors. S2 = S1 + H2D/D2H copies.
"""
import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np

from edgebench.bench import gpu_state


def make_runner(backend, model_path, precision):
    if backend == "trt_python":
        from edgebench.runners.trt_runner import TrtRunner
        return TrtRunner(model_path)
    if backend == "trt_python_graph":
        from edgebench.runners.trt_graph_runner import TrtGraphRunner
        return TrtGraphRunner(model_path)
    if backend.startswith("ort_"):
        from edgebench.runners.ort_runner import OrtRunner
        return OrtRunner(model_path, backend.split("_", 1)[1], precision)
    raise ValueError(backend)


def stats(ms):
    ms = np.asarray(ms, dtype=np.float64)
    return {"p50_ms": float(np.percentile(ms, 50)), "p90_ms": float(np.percentile(ms, 90)),
            "p99_ms": float(np.percentile(ms, 99)), "mean_ms": float(ms.mean()),
            "std_ms": float(ms.std()), "min_ms": float(ms.min())}


def run(fn, n_iters, warm_s=2.0, warm_n=200):
    t0, k = time.perf_counter(), 0
    while k < warm_n or time.perf_counter() - t0 < warm_s:
        fn()
        k += 1
    return np.array([fn() for _ in range(n_iters)], dtype=np.float64), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model key, e.g. yolox_s")
    ap.add_argument("--backend", required=True, choices=["trt_python", "trt_python_graph", "ort_trt", "ort_cuda", "ort_cpu"])
    ap.add_argument("--precision", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--path", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--input", default="artifacts/cache_eval_u8.npy")
    ap.add_argument("--scopes", default="S1,S2")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    is_gpu = a.backend != "ort_cpu"
    g0 = gpu_state.snapshot() if is_gpu else {}
    r = make_runner(a.backend, a.path, a.precision)
    shape = tuple(int(d) for d in r.input_shape)
    src = np.load(a.input, mmap_mode="r")
    x = np.ascontiguousarray(src[: shape[0]]).astype(np.float32)
    if x.shape != shape:  # models with their own normalisation supply their own cache
        x = np.resize(x, shape).astype(np.float32)
    r.load_input(x)
    r.time_s1()
    g1 = gpu_state.snapshot() if is_gpu else {}
    gpu_mem = (g1.get("mem_used_mb") - g0.get("mem_used_mb")) if is_gpu and g0.get("mem_used_mb") is not None else None

    tag = f"{a.model}.{a.backend}.{a.precision}{('.' + a.variant) if a.variant else ''}.b{a.batch}"
    raw = Path("results/raw")
    (raw / "rows").mkdir(parents=True, exist_ok=True)
    (raw / "times").mkdir(parents=True, exist_ok=True)
    for scope in a.scopes.split(","):
        fn = r.time_s1 if scope == "S1" else r.time_s2
        gs = gpu_state.snapshot() if is_gpu else {}
        ms, warm = run(fn, a.iters)
        ge = gpu_state.snapshot() if is_gpu else {}
        np.save(raw / "times" / f"{tag}.{scope}.r{a.repeat}.npy", ms)
        st = stats(ms)
        clk = [c for c in (gs.get("sm_clock_mhz"), ge.get("sm_clock_mhz")) if c]
        row = {"model": a.model, "backend": a.backend, "backend_version": r.version, "precision": a.precision,
               "variant": a.variant, "batch": a.batch, "scope": scope, "device": "RTX 4070" if is_gpu else platform.processor() or "host CPU",
               "n_iters": a.iters, "repeat": a.repeat, **st,
               "throughput_ips": a.batch / st["p50_ms"] * 1e3,
               "gpu_mem_mb": gpu_mem if is_gpu else None,
               "rss_peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "artifact_mb": os.path.getsize(a.path) / 2**20,
               "trt_device_mem_mb": (r.device_memory_bytes / 2**20) if hasattr(r, "device_memory_bytes") else None,
               "metric": "", "metric_value": None, "eval_n": None,
               "clocks_locked": os.environ.get("EDGEBENCH_CLOCKS_LOCKED", "no"),
               "sm_clock_mhz": clk[0] if clk else None,
               "sm_clock_end_mhz": clk[-1] if clk else None,
               "temp_start_c": gs.get("temp_c"), "temp_end_c": ge.get("temp_c"),
               "power_end_w": ge.get("power_w"), "warmup_iters": warm,
               "threads": getattr(r, "threads", None),
               "job_id": "", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "notes": "; ".join(x for x in (a.notes, getattr(r, "fallback_note", "")) if x)}
        (raw / "rows" / f"lat.{tag}.{scope}.r{a.repeat}.json").write_text(json.dumps(row, indent=1))
        print(f"{tag} {scope} r{a.repeat}: p50={st['p50_ms']:.3f} p99={st['p99_ms']:.3f} min={st['min_ms']:.3f} ms "
              f"gpu_mem={gpu_mem} clk={clk}")
    r.close()


if __name__ == "__main__":
    main()
