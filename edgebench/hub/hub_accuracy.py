"""On-device accuracy through AI Hub inference jobs (n = 200 eval images, labelled as such).

For each device x variant the compiled TFLite model runs the first 200 eval images on the
phone; outputs are downloaded, decoded + NMS'd locally and scored with pycocotools on those
200 images. FP32 ONNX (ORT CPU) is scored on the same 200 for a paired comparison.
w8a8 models are compiled with --quantize_io, so inputs are quantized and outputs
dequantized here with the scale/zero-point read from the compiled .tflite.

Stages: submit | collect. State in results/raw/hub_state.json.
"""
import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import qai_hub as hub

from edgebench.data import coco
from edgebench.hub.hub_jobs import DEVICES, MODELS, dev_key, load, save

N = 200
CHUNK = 50


def io_quant(compile_job_id, mk, variant, dk):
    """(in_scale, in_zp, in_dtype, out_scale, out_zp) of the compiled TFLite model."""
    from ai_edge_litert.interpreter import Interpreter
    p = Path(f"artifacts/hub_models/{mk}.{variant}.{dk}.tflite")
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        hub.get_job(compile_job_id).get_target_model().download(str(p))
    it = Interpreter(model_path=str(p))
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    return {"in_scale": float(i["quantization"][0]), "in_zp": int(i["quantization"][1]), "in_dtype": np.dtype(i["dtype"]).name,
            "in_shape": [int(x) for x in i["shape"]],
            "out_scale": float(o["quantization"][0]), "out_zp": int(o["quantization"][1]),
            "out_dtype": np.dtype(o["dtype"]).name, "out_shape": [int(x) for x in o["shape"]]}


def submit(model_keys, devices):
    s = load()
    u8, ids, _ = coco.load_cache("artifacts/cache_eval")
    for mk in model_keys:
        ms = s.get(mk, {})
        m = MODELS[mk]
        for k in [k for k in ms if k.startswith("compile.") and k.endswith(".npu")]:
            _, variant, dk, cu = k.split(".")
            if dk not in devices:
                continue
            ak = f"acc.{variant}.{dk}"
            if len(ms.get(ak, [])) >= N // CHUNK:
                continue
            cj = hub.get_job(ms[k])
            tm = cj.get_target_model()
            if tm is None:
                continue
            q = None
            if variant != "float":
                q = io_quant(ms[k], mk, variant, dk)
                ms[f"ioq.{variant}.{dk}"] = q
            ms.setdefault(ak, [])
            for c in range(len(ms[ak]), N // CHUNK):
                x = np.ascontiguousarray(u8[c * CHUNK:(c + 1) * CHUNK]).astype(np.float32)
                if q:
                    info = np.iinfo(q["in_dtype"])
                    x = np.clip(np.round(x / q["in_scale"]) + q["in_zp"], info.min, info.max).astype(q["in_dtype"])
                data = {m["input"]: [x[i:i + 1] for i in range(x.shape[0])]}
                d = next(dd for dd in DEVICES if dev_key(dd) == dk)
                j = hub.submit_inference_job(model=tm, device=hub.Device(d), inputs=data, profile=False,
                                             name=f"edgebench {mk} {variant} {dk} accuracy {c}")
                ms[ak].append(j.job_id)
                save(s)
                print("accuracy job", mk, ak, c, j.job_id)


def score(dets, img_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco.ANN))
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.imgIds = list(img_ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1])


def collect(model_keys):
    import onnxruntime as ort
    s = load()
    u8, ids, ratios = coco.load_cache("artifacts/cache_eval")
    ids, ratios = ids[:N], ratios[:N]
    rows = Path("results/raw/rows")
    ref = {}
    for mk in model_keys:
        ms = s.get(mk, {})
        m = MODELS[mk]
        refp = Path(f"results/raw/hub_ref_{mk}.json")
        if refp.exists():
            ref[mk] = tuple(json.loads(refp.read_text()))
        if mk not in ref:
            sess = ort.InferenceSession(m["onnx"], providers=["CPUExecutionProvider"])
            dets = []
            for i in range(N):
                out = sess.run(None, {m["input"]: np.ascontiguousarray(u8[i:i + 1]).astype(np.float32)})[0]
                dets += coco.to_coco_dets(ids[i], *coco.postprocess(out[0], ratios[i]))
            ref[mk] = score(dets, ids)
            refp.write_text(json.dumps(ref[mk]))
            print(mk, "FP32 ONNX reference on the same 200:", f"AP={ref[mk][0]*100:.2f} AP50={ref[mk][1]*100:.2f}")
        for ak in [k for k in ms if k.startswith("acc.")]:
            _, variant, dk = ak.split(".")
            jobs = [hub.get_job(j) for j in ms[ak]]
            if len(jobs) < N // CHUNK or not all(j.get_status().success for j in jobs):
                print(mk, ak, "not finished:", [j.get_status().code for j in jobs])
                continue
            q = ms.get(f"ioq.{variant}.{dk}")
            dets, k = [], 0
            for j in jobs:
                cache = Path(f"results/raw/hub_outputs/{j.job_id}.npy")
                cache.parent.mkdir(parents=True, exist_ok=True)
                if cache.exists():
                    arr = np.load(cache)
                else:
                    out = j.download_output_data()
                    arr = np.concatenate([np.asarray(a) for a in list(out.values())[0]], axis=0)
                    np.save(cache, arr)
                if q and np.issubdtype(arr.dtype, np.integer):  # quantized I/O: dequantize
                    arr = (arr.astype(np.float32) - q["out_zp"]) * q["out_scale"]
                arr = arr.astype(np.float32)
                for o in arr:
                    dets += coco.to_coco_dets(ids[k], *coco.postprocess(o, ratios[k]))
                    k += 1
            ap, ap50 = score(dets, ids)
            d = next(dd for dd in DEVICES if dev_key(dd) == dk)
            row = {"model": mk, "backend": "aihub_tflite", "backend_version": f"qai-hub {hub.__version__}",
                   "precision": variant, "variant": "npu", "batch": 1, "scope": "accuracy", "device": d,
                   "metric": "mAP50-95", "metric_value": ap, "ref_value": ref[mk][0], "ap50": ap50, "ref_ap50": ref[mk][1],
                   "eval_n": N, "job_id": ",".join(ms[ak]), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "notes": "on-device outputs via AI Hub inference jobs; first 200 eval images; ref_value = FP32 ONNX on the same 200"}
            (rows / f"hubacc.{mk}.{variant}.{dk}.json").write_text(json.dumps(row, indent=1))
            print(mk, variant, dk, f"on-device AP={ap*100:.2f} AP50={ap50*100:.2f} (FP32 ONNX same 200: {ref[mk][0]*100:.2f})")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("stage", choices=["submit", "collect"])
    ap_.add_argument("--models", nargs="+", default=["yolox_s"])
    ap_.add_argument("--devices", nargs="+", default=["S25", "S22"])
    a = ap_.parse_args()
    submit(a.models, a.devices) if a.stage == "submit" else collect(a.models)
