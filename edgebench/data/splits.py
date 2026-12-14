"""Deterministic calib/eval split of COCO val2017 (seed 0).

calib = 500 images used only for INT8 calibration.
eval  = the remaining 4,500; every precision/backend is scored on these.
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="/data/coco/annotations/instances_val2017.json")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--n-calib", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    with open(a.ann) as f:
        ann = json.load(f)
    ids = sorted(im["id"] for im in ann["images"])
    assert len(ids) == 5000, len(ids)
    assert len(ann["annotations"]) == 36781, len(ann["annotations"])
    rng = random.Random(a.seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    calib = sorted(shuffled[: a.n_calib])
    evl = sorted(shuffled[a.n_calib:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "coco_calib.txt").write_text("\n".join(map(str, calib)) + "\n")
    (out / "coco_eval.txt").write_text("\n".join(map(str, evl)) + "\n")
    (out / "coco_all.txt").write_text("\n".join(map(str, ids)) + "\n")
    print(f"calib={len(calib)} eval={len(evl)} all={len(ids)} -> {out}")


if __name__ == "__main__":
    main()
