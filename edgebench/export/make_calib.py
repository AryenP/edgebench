"""Build preprocessed caches for YOLOX: calib (float32, for quantizers) and eval/all (uint8 memmap).

artifacts/calib_yolox.npy      (500, 3, 640, 640) float32, ~2.5 GB   -- calibration only
artifacts/cache_eval_u8.npy    (4500, 3, 640, 640) uint8             -- accuracy eval
artifacts/cache_all_u8.npy     (5000, ...) uint8                     -- FP32 vs published 40.5
"""
import argparse
from pathlib import Path

import numpy as np

from edgebench.data import coco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    a = ap.parse_args()
    art = Path(a.art)
    art.mkdir(exist_ok=True)
    for split in ("calib", "eval", "all"):
        coco.build_cache(split, str(art / f"cache_{split}"))
        print("cache", split, "ok")
    out = art / "calib_yolox.npy"
    if not out.exists():
        u8, ids, _ = coco.load_cache(str(art / "cache_calib"))
        arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=u8.shape)
        for i in range(0, len(ids), 50):
            arr[i:i + 50] = u8[i:i + 50]
        arr.flush()
    print("calib", np.load(out, mmap_mode="r").shape)


if __name__ == "__main__":
    main()
