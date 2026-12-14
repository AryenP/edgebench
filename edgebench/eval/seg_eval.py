"""Segmentation accuracy (mIoU, mean F1) for one backend x variant on Pascal VOC 2012 val."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from edgebench.bench.latency import make_runner
from edgebench.data import voc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lraspp_mnv3")
    ap.add_argument("--backend", required=True)
    ap.add_argument("--precision", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--path", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tag = f"{a.model}.{a.backend}.{a.precision}{('.' + a.variant) if a.variant else ''}.eval"
    u8, masks, ids = voc.load_eval()
    n = len(ids) if a.limit is None else min(a.limit, len(ids))
    r = make_runner(a.backend, a.path, a.precision)
    conf = np.zeros((voc.NUM_CLASSES, voc.NUM_CLASSES), np.int64)
    per_image = []
    for i in range(n):
        out = r.infer(voc.normalize(np.asarray(u8[i]))[None])
        c = voc.confusion(out[0].argmax(0), np.asarray(masks[i]))
        conf += c
        per_image.append(c)
    m = voc.metrics(conf)
    raw = Path("results/raw")
    (raw / "rows").mkdir(parents=True, exist_ok=True)
    (raw / "seg").mkdir(parents=True, exist_ok=True)
    np.save(raw / "seg" / f"conf_{tag}.npy", np.stack(per_image).astype(np.int32))
    row = {"model": a.model, "backend": a.backend, "backend_version": r.version, "precision": a.precision,
           "variant": a.variant, "batch": 1, "scope": "accuracy",
           "device": "RTX 4070" if a.backend != "ort_cpu" else "host CPU", "eval_n": n, "split": "voc2012_val",
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "notes": getattr(r, "fallback_note", "")}
    for k in ("mIoU", "mF1"):
        (raw / "rows" / f"acc.{tag}.{k}.json").write_text(json.dumps({**row, "metric": k, "metric_value": m[k]}, indent=1))
    print(f"{tag}: mIoU={m['mIoU']*100:.2f} mF1={m['mF1']*100:.2f} n={n}")
    r.close()


if __name__ == "__main__":
    main()
