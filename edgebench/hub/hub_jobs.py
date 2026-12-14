"""Qualcomm AI Hub Workbench jobs: quantize (w8a8) -> compile (TFLite, NPU) -> profile x3.

Idempotent: job ids are kept in results/raw/hub_state.json; re-running resumes.
Stages:  submit  (quantize + compile + profile submissions, non-blocking where possible)
         collect (download profiles, write result rows + results/raw/hub_jobs.csv)
Run in the tools venv after `qai-hub configure`.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import qai_hub as hub

STATE = Path("results/raw/hub_state.json")
DEVICES = ["Samsung Galaxy S25 (Family)", "Samsung Galaxy S22 (Family)"]
MODELS = {
    "yolox_s": {"onnx": "artifacts/yolox_s.fp32.onnx", "input": "images", "shape": (1, 3, 640, 640),
                "calib": "artifacts/calib_yolox.npy"},
    "yolox_s_focusconv": {"onnx": "artifacts/yolox_s_focusconv.fp32.onnx", "input": "images",
                          "shape": (1, 3, 640, 640), "calib": "artifacts/calib_yolox.npy"},
    "lraspp_mnv3": {"onnx": "artifacts/lraspp_mnv3.fp32.onnx", "input": "input", "shape": (1, 3, 520, 520),
                    "calib": "artifacts/calib_lraspp_mnv3.npy"},
}
N_CALIB = 200  # upload-size bound: first 200 of the calibration set
N_PROFILE = 3


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))


def dev_key(d):
    return "S25" if "S25" in d else "S22" if "S22" in d else d.split()[-2]


def submit(model_keys, compute_unit="npu"):
    s = load()
    for mk in model_keys:
        m = MODELS[mk]
        if not Path(m["onnx"]).exists():
            print("missing", m["onnx"])
            continue
        ms = s.setdefault(mk, {})
        if "quantize" not in ms:
            arr = np.load(m["calib"], mmap_mode="r")[:N_CALIB]
            calib = {m["input"]: [np.ascontiguousarray(x[None]).astype(np.float32) for x in arr]}
            q = hub.submit_quantize_job(model=m["onnx"], calibration_data=calib,
                                        weights_dtype=hub.QuantizeDtype.INT8,
                                        activations_dtype=hub.QuantizeDtype.INT8,
                                        name=f"edgebench {mk} w8a8 quantize")
            ms["quantize"] = q.job_id
            save(s)
            print("quantize", mk, q.job_id)
        spec = {m["input"]: (tuple(m["shape"]), "float32")}
        for variant in ("float", "w8a8"):
            for d in DEVICES:
                k = f"compile.{variant}.{dev_key(d)}.{compute_unit}"
                if k in ms:
                    continue
                if variant == "float":
                    src = m["onnx"]
                else:
                    qj = hub.get_job(ms["quantize"])
                    src = qj.get_target_model()  # blocks until the quantize job finishes
                    if src is None:
                        print("quantize job failed:", qj.get_status())
                        break
                opts = f"--target_runtime tflite --compute_unit {compute_unit}" + (" --quantize_io" if variant == "w8a8" else "")
                c = hub.submit_compile_job(model=src, device=hub.Device(d), input_specs=spec, options=opts,
                                           name=f"edgebench {mk} {variant} {dev_key(d)}")
                ms[k] = c.job_id
                save(s)
                print("compile", k, c.job_id)
        for k in [k for k in ms if k.startswith("compile.")]:
            _, variant, dk, cu = k.split(".")
            d = next(x for x in DEVICES if dev_key(x) == dk)
            pk = f"profile.{variant}.{dk}.{cu}"
            if len(ms.get(pk, [])) >= N_PROFILE:
                continue
            cj = hub.get_job(ms[k])
            tm = cj.get_target_model()  # blocks until compile finishes
            if tm is None:
                ms[f"compile_failed.{variant}.{dk}.{cu}"] = str(cj.get_status().message)[:400]
                save(s)
                print("compile failed", k, cj.get_status().message)
                continue
            ms.setdefault(pk, [])
            while len(ms[pk]) < N_PROFILE:
                j = hub.submit_profile_job(model=tm, device=hub.Device(d),
                                           name=f"edgebench {mk} {variant} {dk} profile {len(ms[pk])}")
                ms[pk].append(j.job_id)
                save(s)
                print("profile", pk, j.job_id)


def collect(model_keys):
    s = load()
    rows_dir = Path("results/raw/rows")
    prof_dir = Path("results/raw/hub_profiles")
    rows_dir.mkdir(parents=True, exist_ok=True)
    prof_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for mk in model_keys:
        ms = s.get(mk, {})
        for pk, ids in ms.items():
            if not pk.startswith("profile."):
                continue
            _, variant, dk, cu = pk.split(".")
            for rep, jid in enumerate(ids):
                job = hub.get_job(jid)
                st = job.get_status()
                url = getattr(job, "url", "")
                table.append([mk, variant, dk, cu, "profile", rep, jid, url, st.code])
                if not st.success:
                    continue
                pf = prof_dir / f"{mk}.{variant}.{dk}.{cu}.r{rep}.json"
                if not pf.exists():
                    pf.write_text(json.dumps(job.download_profile(), indent=1))
                prof = json.loads(pf.read_text())
                es = prof["execution_summary"]
                times = np.array(es.get("all_inference_times") or [], dtype=np.float64) / 1e3
                units = {"NPU": 0, "GPU": 0, "CPU": 0}
                for layer in prof.get("execution_detail", []):
                    u = layer.get("compute_unit")
                    units[u] = units.get(u, 0) + 1
                peak = es.get("inference_memory_peak_range") or [None, None]
                row = {"model": mk, "backend": "aihub_tflite", "backend_version": f"qai-hub {hub.__version__}",
                       "precision": variant, "variant": cu, "batch": 1, "scope": "on-device",
                       "device": next(x for x in DEVICES if dev_key(x) == dk), "n_iters": int(times.size) or 100,
                       "repeat": rep, "min_ms": es["estimated_inference_time"] / 1e3,
                       "p50_ms": float(np.median(times)) if times.size else None,
                       "p90_ms": float(np.percentile(times, 90)) if times.size else None,
                       "p99_ms": float(np.percentile(times, 99)) if times.size else None,
                       "mean_ms": float(times.mean()) if times.size else None,
                       "std_ms": float(times.std()) if times.size else None,
                       "throughput_ips": None, "gpu_mem_mb": None,
                       "peak_mem_mb": (peak[1] / 2**20) if peak[1] is not None else None,
                       "first_load_ms": (es.get("first_load_time") or 0) / 1e3,
                       "warm_load_ms": (es.get("warm_load_time") or 0) / 1e3,
                       "layers_npu": units.get("NPU", 0), "layers_gpu": units.get("GPU", 0),
                       "layers_cpu": units.get("CPU", 0),
                       "metric": "", "metric_value": None, "eval_n": None, "clocks_locked": "n/a",
                       "job_id": jid, "job_url": url, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "notes": "AI Hub statistic: min over on-device runs (estimated_inference_time); p50 from all_inference_times"}
                (rows_dir / f"hub.{mk}.{variant}.{dk}.{cu}.r{rep}.json").write_text(json.dumps(row, indent=1))
                print(mk, variant, dk, cu, rep, f"min={row['min_ms']:.3f} ms", f"p50={row['p50_ms']}", units)
        for k, v in ms.items():
            if k.startswith("compile.") or k == "quantize":
                job = hub.get_job(v)
                table.append([mk, k, "", "", "compile" if k != "quantize" else "quantize", "", v,
                              getattr(job, "url", ""), job.get_status().code])
    with open("results/raw/hub_jobs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "device", "compute_unit", "kind", "repeat", "job_id", "url", "status"])
        w.writerows(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["submit", "collect"], nargs="?", default="submit")
    ap.add_argument("--models", nargs="+", default=["yolox_s"])
    ap.add_argument("--compute-unit", default="npu")
    a = ap.parse_args()
    if a.stage == "submit":
        submit(a.models, a.compute_unit)
    else:
        collect(a.models)
