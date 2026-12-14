"""Does the Focus -> conv swap also help Qualcomm's own YOLOX export?

Our headline phone finding was measured on the upstream YOLOX ONNX export. Before reporting
it to qualcomm/ai-hub-models, this checks it on *their* model class
(qai_hub_models.models.yolox, default options, traced to TorchScript the way their export
script does) with and without the exact-equivalent stem swap.

Stages:  submit  (trace both variants, compile for TFLite on the S25, 3 profile jobs each)
         collect (min / median inference time, layer counts, slowest layers)
Run in .venv-qaihm (scripts/qc_focus.sh). State: results/raw/qc_focus_state.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import qai_hub as hub
import torch

from edgebench.export.export_yolox_focusconv import FocusConv

STATE = Path("results/raw/qc_focus_state.json")
OUT = Path("results/raw/qc_focus_check.json")
DEVICE = "Samsung Galaxy S25 (Family)"
RUNTIMES = {"tflite": "--target_runtime tflite",
            "tflite_nhwc": "--target_runtime tflite --force_channel_last_input image",  # what qai_hub_models export uses
            "qnn_dlc": "--target_runtime qnn_dlc"}
N_PROFILE = 3


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


def build(variant):
    from qai_hub_models.models.yolox import Model
    m = Model.from_pretrained()
    if variant == "focusconv":
        m.model.backbone.backbone.stem = FocusConv(m.model.backbone.backbone.stem)
    return m.eval()


def submit():
    s = load()
    ref = build("stock")
    spec = ref.get_input_spec()
    name, ts0 = next(iter(spec.items()))
    shape, dtype = (tuple(ts0.shape), ts0.dtype) if hasattr(ts0, "shape") else (tuple(ts0[0]), ts0[1])
    x = torch.rand(shape, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        y_ref = ref(x)
    for variant in ("stock", "focusconv"):
        vs = s.setdefault(variant, {})
        m = ref if variant == "stock" else build(variant)
        if variant == "focusconv":
            with torch.no_grad():
                y = m(x)
            diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(y_ref, y)]
            vs["max_abs_diff_vs_stock"] = diffs
            print("focusconv max abs diff vs stock per output:", diffs)
            assert max(diffs) < 1e-2, diffs
        if "model_id" not in vs:
            ts = torch.jit.trace(m, x, check_trace=False)
            p = Path(f"artifacts/qc_yolox_{variant}.pt")
            torch.jit.save(ts, str(p))
            vs["model_id"] = hub.upload_model(str(p), name=f"edgebench qaihm yolox {variant}").model_id
            save(s)
        for rt, opts in RUNTIMES.items():
            ck = f"compile.{rt}"
            if ck not in vs:
                c = hub.submit_compile_job(model=hub.get_model(vs["model_id"]), device=hub.Device(DEVICE),
                                           input_specs={name: (tuple(shape), dtype)}, options=opts,
                                           name=f"edgebench qaihm yolox {variant} {rt}")
                vs[ck] = c.job_id
                save(s)
                print("compile", variant, rt, c.job_id)
    for variant, vs in s.items():
        for rt in RUNTIMES:
            pk = f"profile.{rt}"
            if len(vs.get(pk, [])) >= N_PROFILE:
                continue
            tm = hub.get_job(vs[f"compile.{rt}"]).get_target_model()  # blocks until compiled
            if tm is None:
                print("compile failed", variant, rt)
                continue
            vs.setdefault(pk, [])
            while len(vs[pk]) < N_PROFILE:
                j = hub.submit_profile_job(model=tm, device=hub.Device(DEVICE),
                                           name=f"edgebench qaihm yolox {variant} {rt} profile {len(vs[pk])}")
                vs[pk].append(j.job_id)
                save(s)
                print("profile", variant, rt, j.job_id)


def collect():
    s = load()
    res = {"device": DEVICE, "qai_hub": str(hub.__version__), "runs": []}
    for variant, vs in s.items():
        for rt in RUNTIMES:
            for rep, jid in enumerate(vs.get(f"profile.{rt}", [])):
                job = hub.get_job(jid)
                st = job.wait()  # blocks until the device run finishes
                if not st.success:
                    print(variant, rt, rep, jid, st.code)
                    continue
                prof = job.download_profile()
                es = prof["execution_summary"]
                times = np.array(es.get("all_inference_times") or [], dtype=np.float64) / 1e3
                layers = prof.get("execution_detail", [])
                units = {}
                for layer in layers:
                    units[layer.get("compute_unit")] = units.get(layer.get("compute_unit"), 0) + 1
                top = sorted(layers, key=lambda l: -(l.get("execution_time") or 0))[:6]
                tot = sum((l.get("execution_time") or 0) for l in layers) or 1
                r = {"variant": variant, "runtime": rt, "repeat": rep, "job_id": jid, "url": job.url,
                     "min_ms": es["estimated_inference_time"] / 1e3,
                     "p50_ms": float(np.median(times)) if times.size else None, "layers": units,
                     "top_layers": [{"name": l.get("name"), "type": l.get("type"),
                                     "share": round((l.get("execution_time") or 0) / tot, 3)} for l in top]}
                res["runs"].append(r)
                print(variant, rt, rep, f"min={r['min_ms']:.3f}", f"p50={r['p50_ms']}", units,
                      [(t["type"], t["share"]) for t in r["top_layers"][:4]])
    summ = {}
    for r in res["runs"]:
        summ.setdefault(f"{r['variant']}.{r['runtime']}", []).append(r["min_ms"])
    res["summary_min_ms"] = {k: {"median_of_runs": float(np.median(v)), "min": min(v), "max": max(v)} for k, v in summ.items()}
    res["max_abs_diff_vs_stock"] = s.get("focusconv", {}).get("max_abs_diff_vs_stock")
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary_min_ms"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["submit", "collect"])
    a = ap.parse_args()
    submit() if a.stage == "submit" else collect()
