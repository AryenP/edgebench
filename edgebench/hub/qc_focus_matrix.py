"""Focus -> conv on Qualcomm's YOLOX recipe, widened: 2 model sizes x 2 precisions x 3 phones.

Follows qai_hub_models' own export recipe (compile options from
Model.get_hub_compile_options, i.e. channel-last input, named outputs, and for w8a8
`--quantize_io --quantize_io_type uint8`; w8a8 = TorchScript -> ONNX compile job ->
AI Hub quantize job -> TFLite compile job). The only change between the two variants is
the stem: stock `Focus` versus the exactly equivalent 2x2 stride-2 conv (`FocusConv`).

  models      yolox_s (their published checkpoint), yolox_m (upstream weights in their wrapper)
  precisions  float, w8a8
  devices     Samsung Galaxy S25 / S24 / S23 (Family)
  runtime     TFLite, 3 profile jobs per cell

Calibration for w8a8: the same 200 COCO val2017 images for both variants (taken from this
repo's calibration split, converted to the model's RGB [0,1] input). Calibration data affects
accuracy, not latency; it is not Qualcomm's own calibration sample.

Stages:  submit | collect      State: results/raw/qc_matrix_state.json
Run in .venv-qaihm: scripts/qc_focus.sh matrix-submit | matrix-collect
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import qai_hub as hub
import torch

from edgebench.export.export_yolox_focusconv import FocusConv

STATE = Path("results/raw/qc_matrix_state.json")
OUT = Path("results/raw/qc_focus_matrix.json")
DEVICES = {"S25": "Samsung Galaxy S25 (Family)", "S24": "Samsung Galaxy S24 (Family)", "S23": "Samsung Galaxy S23 (Family)"}
MODELS = ("yolox_s", "yolox_m")
VARIANTS = ("stock", "focusconv")
PRECISIONS = ("float", "w8a8")
N_PROFILE = 3
N_CALIB = 200
YOLOX_M_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth"


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


def build(model, variant):
    from qai_hub_models.models.yolox import Model
    from qai_hub_models.models.yolox.model import _load_yolox_source_model_from_weights
    if model == "yolox_s":
        m = Model.from_pretrained()
    else:
        w = Path("weights/yolox_m.pth")
        if not w.exists():
            w.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(YOLOX_M_URL, w)
        m = Model(_load_yolox_source_model_from_weights(str(w), "yolox_m.pth"))
    if variant == "focusconv":
        m.model.backbone.backbone.stem = FocusConv(m.model.backbone.backbone.stem)
    return m.eval()


def opts(m, runtime, precision):
    from qai_hub_models import Precision
    from qai_hub_models.models.common import TargetRuntime
    return m.get_hub_compile_options(getattr(TargetRuntime, runtime), getattr(Precision, precision))


def calib():
    arr = np.load("artifacts/calib_yolox.npy", mmap_mode="r")[:N_CALIB]  # BGR, 0..255, CHW, letterboxed
    return {"image": [np.ascontiguousarray(x[::-1][None] / 255.0).astype(np.float32) for x in arr]}


def submit():
    s = load()
    cal = None
    for model in MODELS:
        ref = None
        for variant in VARIANTS:
            ms = s.setdefault(f"{model}.{variant}", {})
            m = build(model, variant)
            spec = m.get_input_spec()
            name, ts0 = next(iter(spec.items()))
            shape, dtype = tuple(ts0.shape), ts0.dtype
            x = torch.rand(shape, generator=torch.Generator().manual_seed(0))
            with torch.no_grad():
                y = m(x)
            if variant == "stock":
                ref = y
            else:
                ms["max_abs_diff_vs_stock"] = [float((a.float() - b.float()).abs().max()) for a, b in zip(ref, y)]
                assert max(ms["max_abs_diff_vs_stock"]) < 1e-2, ms["max_abs_diff_vs_stock"]
            ispec = {name: (shape, dtype)}
            if "model_id" not in ms:
                p = Path(f"artifacts/qcm_{model}_{variant}.pt")
                torch.jit.save(torch.jit.trace(m, x, check_trace=False), str(p))
                ms["model_id"] = hub.upload_model(str(p), name=f"edgebench qaihm {model} {variant}").model_id
                save(s)
            src = hub.get_model(ms["model_id"])
            for dk, d in DEVICES.items():
                k = f"compile.float.{dk}"
                if k not in ms:
                    o = opts(m, "TFLITE", "float")
                    ms.setdefault("options", {})["float"] = o
                    ms[k] = hub.submit_compile_job(model=src, device=hub.Device(d), input_specs=ispec, options=o,
                                                   name=f"edgebench qaihm {model} {variant} float {dk}").job_id
                    save(s)
                    print("compile", model, variant, "float", dk, ms[k])
            if "onnx" not in ms:
                ms["onnx"] = hub.submit_compile_job(model=src, device=hub.Device(DEVICES["S25"]), input_specs=ispec,
                                                    options=opts(m, "ONNX", "float"),
                                                    name=f"edgebench qaihm {model} {variant} onnx").job_id
                save(s)
            if "quantize" not in ms:
                onnx_model = hub.get_job(ms["onnx"]).get_target_model()  # blocks
                assert onnx_model is not None, "onnx compile failed"
                cal = cal or calib()
                ms["quantize"] = hub.submit_quantize_job(model=onnx_model, calibration_data=cal,
                                                         weights_dtype=hub.QuantizeDtype.INT8,
                                                         activations_dtype=hub.QuantizeDtype.INT8,
                                                         name=f"edgebench qaihm {model} {variant} w8a8").job_id
                save(s)
                print("quantize", model, variant, ms["quantize"])
            for dk, d in DEVICES.items():
                k = f"compile.w8a8.{dk}"
                if k not in ms:
                    q = hub.get_job(ms["quantize"]).get_target_model()  # blocks
                    assert q is not None, "quantize failed"
                    o = opts(m, "TFLITE", "w8a8")
                    ms["options"]["w8a8"] = o
                    ms[k] = hub.submit_compile_job(model=q, device=hub.Device(d), input_specs=ispec, options=o,
                                                   name=f"edgebench qaihm {model} {variant} w8a8 {dk}").job_id
                    save(s)
                    print("compile", model, variant, "w8a8", dk, ms[k])
    for key, ms in s.items():
        for prec in PRECISIONS:
            for dk, d in DEVICES.items():
                pk = f"profile.{prec}.{dk}"
                if len(ms.get(pk, [])) >= N_PROFILE:
                    continue
                tm = hub.get_job(ms[f"compile.{prec}.{dk}"]).get_target_model()
                if tm is None:
                    ms[f"compile_failed.{prec}.{dk}"] = True
                    save(s)
                    print("compile failed", key, prec, dk)
                    continue
                ms.setdefault(pk, [])
                while len(ms[pk]) < N_PROFILE:
                    j = hub.submit_profile_job(model=tm, device=hub.Device(d),
                                               name=f"edgebench qaihm {key} {prec} {dk} profile {len(ms[pk])}")
                    ms[pk].append(j.job_id)
                    save(s)
    print("SUBMIT_DONE")


def collect():
    s = load()
    res = {"qai_hub": str(hub.__version__), "devices": DEVICES, "runs": [], "equivalence": {}, "options": {}}
    for key, ms in s.items():
        if "max_abs_diff_vs_stock" in ms:
            res["equivalence"][key] = ms["max_abs_diff_vs_stock"]
        res["options"][key] = ms.get("options")
        for prec in PRECISIONS:
            for dk in DEVICES:
                for rep, jid in enumerate(ms.get(f"profile.{prec}.{dk}", [])):
                    job = hub.get_job(jid)
                    st = job.wait()
                    if not st.success:
                        print(key, prec, dk, rep, jid, st.code)
                        res["runs"].append({"key": key, "precision": prec, "device": dk, "repeat": rep, "job_id": jid, "status": st.code})
                        continue
                    prof = job.download_profile()
                    es = prof["execution_summary"]
                    layers = prof.get("execution_detail", [])
                    units = {}
                    for layer in layers:
                        units[layer.get("compute_unit")] = units.get(layer.get("compute_unit"), 0) + 1
                    tot = sum((l.get("execution_time") or 0) for l in layers) or 1
                    top = sorted(layers, key=lambda l: -(l.get("execution_time") or 0))[:4]
                    times = np.array(es.get("all_inference_times") or [], dtype=np.float64) / 1e3
                    res["runs"].append({"key": key, "precision": prec, "device": dk, "repeat": rep, "job_id": jid,
                                        "status": "SUCCESS", "min_ms": es["estimated_inference_time"] / 1e3,
                                        "p50_ms": float(np.median(times)) if times.size else None, "layers": units,
                                        "top_layers": [[l.get("type"), round((l.get("execution_time") or 0) / tot, 3)] for l in top]})
    cells = {}
    for r in res["runs"]:
        if r["status"] == "SUCCESS":
            cells.setdefault(f"{r['key']}.{r['precision']}.{r['device']}", []).append(r["min_ms"])
    res["summary_min_ms"] = {k: {"median_of_runs": float(np.median(v)), "min": min(v), "max": max(v), "n": len(v)}
                             for k, v in sorted(cells.items())}
    OUT.write_text(json.dumps(res, indent=1))
    for model in MODELS:
        for prec in PRECISIONS:
            for dk in DEVICES:
                a = res["summary_min_ms"].get(f"{model}.stock.{prec}.{dk}")
                b = res["summary_min_ms"].get(f"{model}.focusconv.{prec}.{dk}")
                if a and b:
                    print(f"{model} {prec} {dk}: stock {a['median_of_runs']:.3f} ({a['min']:.3f}-{a['max']:.3f})  "
                          f"conv {b['median_of_runs']:.3f} ({b['min']:.3f}-{b['max']:.3f})  "
                          f"{(b['median_of_runs'] / a['median_of_runs'] - 1) * 100:+.1f}%")
                else:
                    print(f"{model} {prec} {dk}: incomplete", bool(a), bool(b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["submit", "collect"])
    a = ap.parse_args()
    submit() if a.stage == "submit" else collect()
