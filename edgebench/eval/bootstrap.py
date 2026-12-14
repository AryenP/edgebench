"""Paired bootstrap 95% CI over images for the AP difference between two detection files.

pycocotools matching (evaluate) is run once per file; each bootstrap resample then
re-accumulates AP with per-image multiplicities as weights, which is exactly AP on the
resampled image multiset (the global score order of detections does not change).
Same resampled images are used for both files (paired).
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from edgebench.data import coco


def prepare(gt, dets_path, img_ids):
    """Per category: detections sorted by score with tp/fp flags (T, D), image index, gt count per image."""
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(json.loads(Path(dets_path).read_text()))
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = list(img_ids)
        ev.evaluate()
    idx = {iid: i for i, iid in enumerate(ev.params.imgIds)}
    by_cat = {}
    for e in ev.evalImgs:
        if e is None or e["aRng"] != ev.params.areaRng[0]:
            continue
        by_cat.setdefault(e["category_id"], []).append(e)
    cats = []
    for cid, es in by_cat.items():
        scores = np.concatenate([np.asarray(e["dtScores"], np.float64) for e in es])
        order = np.argsort(-scores, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"] for e in es], axis=1)[:, order]
        dtig = np.concatenate([e["dtIgnore"] for e in es], axis=1)[:, order]
        img = np.concatenate([np.full(len(e["dtScores"]), idx[e["image_id"]]) for e in es])[order]
        ngt = np.zeros(len(idx))
        for e in es:
            ngt[idx[e["image_id"]]] += int((np.asarray(e["gtIgnore"]) == 0).sum())
        tp = np.logical_and(dtm != 0, ~dtig.astype(bool)).astype(np.float64)
        fp = np.logical_and(dtm == 0, ~dtig.astype(bool)).astype(np.float64)
        cats.append((tp, fp, img.astype(np.int64), ngt))
    return cats, len(idx), ev.params.recThrs


def ap(cats, mult, rec_thrs):
    """COCO AP (IoU .50:.95) and AP50 for image multiplicities `mult`."""
    per_t = []
    for tp, fp, img, ngt in cats:
        npig = float((ngt * mult).sum())
        if npig == 0:
            continue
        w = mult[img]
        tps = np.cumsum(tp * w, axis=1)
        fps = np.cumsum(fp * w, axis=1)
        if tps.shape[1] == 0:
            per_t.append(np.zeros(tp.shape[0]))
            continue
        rc = tps / npig
        pr = tps / (fps + tps + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        out = np.zeros(tp.shape[0])
        for t in range(tp.shape[0]):
            inds = np.searchsorted(rc[t], rec_thrs, side="left")
            ok = inds < rc.shape[1]
            q = np.zeros(len(rec_thrs))
            q[ok] = pr[t, inds[ok]]
            out[t] = q.mean()
        per_t.append(out)
    m = np.stack(per_t)
    return float(m.mean()), float(m[:, 0].mean())


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--base", required=True, help="dets json of the reference (FP32)")
    ap_.add_argument("--other", required=True, nargs="+")
    ap_.add_argument("--split", default="eval")
    ap_.add_argument("--n", type=int, default=1000)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--out", default="results/raw/bootstrap.json")
    a = ap_.parse_args()
    ids = coco.read_split(a.split)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco.ANN))
    base, n_img, rec = prepare(gt, a.base, ids)
    ones = np.ones(n_img)
    base_ap = ap(base, ones, rec)
    rng = np.random.RandomState(a.seed)
    mults = [np.bincount(rng.randint(0, n_img, n_img), minlength=n_img).astype(np.float64) for _ in range(a.n)]
    base_bs = np.array([ap(base, m, rec)[0] for m in mults])
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    out[Path(a.base).stem] = {"AP": base_ap[0], "AP50": base_ap[1],
                              "AP_ci95": [float(np.percentile(base_bs, 2.5)), float(np.percentile(base_bs, 97.5))]}
    for o in a.other:
        cats, _, _ = prepare(gt, o, ids)
        o_ap = ap(cats, ones, rec)
        d = np.array([ap(cats, m, rec)[0] for m in mults]) - base_bs
        out[Path(o).stem] = {"AP": o_ap[0], "AP50": o_ap[1], "base": Path(a.base).stem,
                             "dAP": o_ap[0] - base_ap[0],
                             "dAP_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                             "n_resamples": a.n, "n_images": n_img}
        print(Path(o).stem, f"AP={o_ap[0]*100:.2f} dAP={out[Path(o).stem]['dAP']*100:+.2f} "
              f"CI95=[{out[Path(o).stem]['dAP_ci95'][0]*100:+.2f}, {out[Path(o).stem]['dAP_ci95'][1]*100:+.2f}]")
        Path(a.out).write_text(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("base", Path(a.base).stem, f"AP={base_ap[0]*100:.2f} AP50={base_ap[1]*100:.2f}")


if __name__ == "__main__":
    main()
