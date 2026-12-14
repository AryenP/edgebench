"""COCO accuracy for one backend x variant on a cached split (default: 4,500 eval images).

Preprocessing is done once (uint8 cache); inference runs through the same runner used
for latency; decode + NMS on CPU; scored with pycocotools. Writes
results/raw/dets_<tag>.json, per-image stats for the paired bootstrap, and a row JSON.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from edgebench.bench.latency import make_runner
from edgebench.data import coco


def run_inference(runner, u8, ids, ratios, limit=None):
    dets, post_ms = [], []
    n = len(ids) if limit is None else min(limit, len(ids))
    bs = int(runner.input_shape[0])
    for i in range(0, n, bs):
        x = np.ascontiguousarray(u8[i:i + bs]).astype(np.float32)
        real = x.shape[0]
        if real < bs:
            x = np.concatenate([x, np.zeros((bs - real, *x.shape[1:]), np.float32)])
        out = runner.infer(x)
        for j in range(real):
            t0 = time.perf_counter()
            b, s, c = coco.postprocess(out[j], ratios[i + j])
            post_ms.append((time.perf_counter() - t0) * 1e3)
            dets += coco.to_coco_dets(ids[i + j], b, s, c)
    return dets, ids[:n], float(np.median(post_ms))


def score(gt, dets, img_ids):
    if not dets:
        return {"AP": 0.0, "AP50": 0.0}, None
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = list(img_ids)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1])}, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolox_s")
    ap.add_argument("--backend", required=True)
    ap.add_argument("--precision", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--path", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    tag = f"{a.model}.{a.backend}.{a.precision}{('.' + a.variant) if a.variant else ''}.{a.split}"
    raw = Path("results/raw")
    (raw / "rows").mkdir(parents=True, exist_ok=True)
    (raw / "dets").mkdir(parents=True, exist_ok=True)
    u8, ids, ratios = coco.load_cache(f"artifacts/cache_{a.split}")
    r = make_runner(a.backend, a.path, a.precision)
    dets, used, post_ms = run_inference(r, u8, ids, ratios, a.limit)
    (raw / "dets" / f"dets_{tag}.json").write_text(json.dumps(dets))
    gt = COCO(str(coco.ANN))
    res, _ = score(gt, dets, used)
    row = {"model": a.model, "backend": a.backend, "backend_version": r.version, "precision": a.precision,
           "variant": a.variant, "batch": int(r.input_shape[0]), "scope": "accuracy", "device": "RTX 4070" if a.backend != "ort_cpu" else "host CPU",
           "eval_n": len(used), "split": a.split, "postproc_p50_ms": post_ms,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "notes": getattr(r, "fallback_note", "")}
    for metric, v in (("mAP50-95", res["AP"]), ("mAP50", res["AP50"])):
        (raw / "rows" / f"acc.{tag}.{metric}.json").write_text(json.dumps({**row, "metric": metric, "metric_value": v}, indent=1))
    print(f"{tag}: AP={res['AP']*100:.2f} AP50={res['AP50']*100:.2f} n={len(used)}")
    r.close()


if __name__ == "__main__":
    main()
