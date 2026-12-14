"""Scope S3: end-to-end single-image latency for YOLOX-s on the TensorRT engine.

Per image: JPEG decode (cv2.imdecode from bytes already in RAM, so disk is excluded)
-> letterbox + uint8->float32 -> H2D copy -> engine (CUDA graph, spin-wait) -> D2H copy
-> decode + class-aware NMS at a deployment threshold (conf 0.25, IoU 0.65; the mAP
threshold of 0.001 would time an unrealistic number of boxes).

One fresh process per repeat; 200 eval images, first 50 used as warm-up, each stage timed
separately with perf_counter. Rows: scope S3 (total) with the stage medians as extra columns.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from edgebench.bench import gpu_state
from edgebench.bench.latency import stats
from edgebench.data import coco
from edgebench.runners.trt_graph_runner import TrtGraphRunner
from edgebench.runners.trt_runner import _ck, cudart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--path", required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--n", type=int, default=1050)
    ap.add_argument("--warm", type=int, default=50)
    a = ap.parse_args()

    cv2.setNumThreads(1)
    ids = coco.read_split("eval")[: a.n]
    blobs = [np.frombuffer(coco.img_path(i).read_bytes(), np.uint8) for i in ids]
    r = TrtGraphRunner(a.path)
    b_in, b_out = r.bufs[r.inputs[0]], r.bufs[r.outputs[0]]
    gs = gpu_state.snapshot()
    T = {k: [] for k in ("decode", "pre", "infer", "post", "total")}
    ndet = []
    for k, blob in enumerate(blobs):
        t0 = time.perf_counter()
        img = cv2.imdecode(blob, cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        chw, ratio = coco.preproc_u8(img)
        np.copyto(b_in["host"], chw[None], casting="unsafe")
        t2 = time.perf_counter()
        r._h2d()
        _ck(cudart.cudaGraphLaunch(r.graph_exec, r.stream))
        r._d2h()
        _ck(cudart.cudaStreamSynchronize(r.stream))
        t3 = time.perf_counter()
        boxes, scores, cls = coco.postprocess(b_out["host"][0].astype(np.float32), ratio, conf_thr=0.25)
        t4 = time.perf_counter()
        if k >= a.warm:
            for name, v in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                T[name].append(v * 1e3)
            ndet.append(len(scores))
    ge = gpu_state.snapshot()
    st = stats(T["total"])
    tag = f"yolox_s.trt_python_graph.{a.precision}{('.' + a.variant) if a.variant else ''}.b1"
    raw = Path("results/raw")
    np.save(raw / "times" / f"{tag}.S3.r{a.repeat}.npy", np.array([T[k] for k in T], dtype=np.float32))
    row = {"model": "yolox_s", "backend": "trt_python_graph", "backend_version": r.version, "precision": a.precision,
           "variant": a.variant, "batch": 1, "scope": "S3", "device": "RTX 4070", "n_iters": len(T["total"]),
           "repeat": a.repeat, **st, "throughput_ips": 1e3 / st["p50_ms"], "gpu_mem_mb": None,
           "artifact_mb": os.path.getsize(a.path) / 2**20, "metric": "", "metric_value": None, "eval_n": None,
           "clocks_locked": "no", "sm_clock_mhz": gs.get("sm_clock_mhz"), "sm_clock_end_mhz": ge.get("sm_clock_mhz"),
           "s3_decode_p50_ms": float(np.median(T["decode"])), "s3_pre_p50_ms": float(np.median(T["pre"])),
           "s3_infer_p50_ms": float(np.median(T["infer"])), "s3_post_p50_ms": float(np.median(T["post"])),
           "s3_mean_dets": float(np.mean(ndet)), "job_id": "", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "notes": "S3 = decode+letterbox+H2D+engine+D2H+NMS(conf 0.25); single-thread host; " + r.fallback_note}
    (raw / "rows" / f"lat.{tag}.S3.r{a.repeat}.json").write_text(json.dumps(row, indent=1))
    print(f"{tag} S3 r{a.repeat}: total p50={st['p50_ms']:.3f} decode={row['s3_decode_p50_ms']:.3f} pre={row['s3_pre_p50_ms']:.3f} "
          f"infer={row['s3_infer_p50_ms']:.3f} post={row['s3_post_p50_ms']:.3f} ms dets/img={row['s3_mean_dets']:.1f}")
    r.close()


if __name__ == "__main__":
    main()
