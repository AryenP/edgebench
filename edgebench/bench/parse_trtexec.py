"""Turn trtexec --exportTimes JSON + logs into result rows (scope S1 = GPU compute time)."""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from edgebench.bench.latency import stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trt10")
    ap.add_argument("--model", default="yolox_s")
    a = ap.parse_args()
    raw = Path("results/raw")
    (raw / "rows").mkdir(parents=True, exist_ok=True)
    for f in sorted((raw / "trtexec").glob(f"times_{a.model}.*.{a.tag}.r*.json")):
        m = re.match(rf"times_{a.model}\.(.+)\.b(\d+)\.{a.tag}\.r(\d+)\.json", f.name)
        if not m:
            continue
        variant_full, batch, rep = m.group(1), int(m.group(2)), int(m.group(3))
        precision = variant_full.split("_")[0]
        variant = variant_full[len(precision) + 1:] if "_" in variant_full else ""
        times = json.loads(f.read_text())
        comp = np.array([t.get("computeMs", t.get("endComputeMs", 0) - t.get("startComputeMs", 0)) for t in times])
        if comp.size == 0:
            continue
        (raw / "times").mkdir(parents=True, exist_ok=True)  # compact copy of every per-iteration time (the JSON is not committed)
        np.save(raw / "times" / f"{a.model}.trt_trtexec_{a.tag}.{variant_full}.b{batch}.S1.r{rep}.npy", comp.astype(np.float32))
        log = (raw / "logs" / f"trtexec_{a.model}.{variant_full}.b{batch}.{a.tag}.r{rep}.log").read_text(errors="ignore")
        ver = re.search(r"TensorRT version: ([\d.]+)", log)
        enq = re.search(r"Enqueue Time: min = [\d.]+ ms, max = [\d.]+ ms, mean = ([\d.]+) ms, median = ([\d.]+)", log)
        st = stats(comp)

        def g(kind, key):
            p = raw / "trtexec" / f"gpu_{a.model}.{variant_full}.b{batch}.{a.tag}.r{rep}.{kind}.json"
            try:
                return json.loads(p.read_text()).get(key)
            except Exception:
                return None
        plan = Path(f"artifacts/engines_{a.tag}/{a.model}.{variant_full}.b{batch}.plan")
        notes = []
        if enq and float(enq.group(2)) > st["p50_ms"]:
            notes.append("host-bound: enqueue median > GPU compute median")
        row = {"model": a.model, "backend": "trt_trtexec" if a.tag == "trt10" else "trt11_trtexec", "backend_version": ver.group(1) if ver else a.tag,
               "precision": precision, "variant": variant, "batch": batch, "scope": "S1", "device": "RTX 4070",
               "n_iters": int(comp.size), "repeat": rep, **st, "throughput_ips": batch / st["p50_ms"] * 1e3,
               "gpu_mem_mb": None, "artifact_mb": plan.stat().st_size / 2**20 if plan.exists() else None,
               "enqueue_median_ms": float(enq.group(2)) if enq else None,
               "metric": "", "metric_value": None, "eval_n": None,
               "clocks_locked": os.environ.get("EDGEBENCH_CLOCKS_LOCKED", "no"),
               "sm_clock_mhz": g("pre", "sm_clock_mhz"), "sm_clock_end_mhz": g("post", "sm_clock_mhz"),
               "temp_start_c": g("pre", "temp_c"), "temp_end_c": g("post", "temp_c"),
               "job_id": "", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(f.stat().st_mtime)),
               "notes": "; ".join(notes)}
        out = raw / "rows" / f"lat.{a.model}.trt_trtexec_{a.tag}.{variant_full}.b{batch}.S1.r{rep}.json"
        out.write_text(json.dumps(row, indent=1))
        print(f"{variant_full} b{batch} r{rep}: p50={st['p50_ms']:.3f} ms n={comp.size}")


if __name__ == "__main__":
    main()
