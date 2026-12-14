"""Pascal VOC 2012 segmentation data for the fallback segmentation model (LRASPP-MobileNetV3-Large).

Fixed 520x520 input: image resized bilinear (RGB, /255, ImageNet mean/std), mask resized
nearest to 520x520. mIoU over 21 classes, label 255 ignored, on the official val list
(1,449 images). Calibration images come from the official *train* list, never from val.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

_DATA = Path(os.environ.get("EDGEBENCH_DATA") or ("/data" if Path("/data/voc").exists() else Path.home() / "data"))
VOC = _DATA / "voc" / "VOCdevkit" / "VOC2012"
HW = (520, 520)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
NUM_CLASSES = 21


def ids(split):
    return (VOC / "ImageSets" / "Segmentation" / f"{split}.txt").read_text().split()


def load_u8(name):
    img = cv2.imread(str(VOC / "JPEGImages" / f"{name}.jpg"))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (HW[1], HW[0]), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def load_mask(name):
    from PIL import Image
    m = np.array(Image.open(VOC / "SegmentationClass" / f"{name}.png"))  # palette indices
    return cv2.resize(m, (HW[1], HW[0]), interpolation=cv2.INTER_NEAREST)


def normalize(u8):
    return ((u8.astype(np.float32) / 255.0) - MEAN) / STD


def build_caches(art="artifacts", n_calib=300, seed=0):
    art = Path(art)
    ev = art / "cache_voc_val_u8.npy"
    if not ev.exists():
        names = ids("val")
        x = np.lib.format.open_memmap(ev, mode="w+", dtype=np.uint8, shape=(len(names), 3, *HW))
        y = np.lib.format.open_memmap(art / "cache_voc_val_mask.npy", mode="w+", dtype=np.uint8, shape=(len(names), *HW))
        for i, n in enumerate(names):
            x[i], y[i] = load_u8(n), load_mask(n)
        x.flush(); y.flush()
        (art / "cache_voc_val_meta.json").write_text(json.dumps({"ids": names}))
    cal = art / "calib_lraspp_mnv3.npy"
    if not cal.exists():
        val = set(ids("val"))
        train = [n for n in ids("train") if n not in val]
        rng = np.random.RandomState(seed)
        pick = sorted(rng.choice(len(train), size=min(n_calib, len(train)), replace=False).tolist())
        names = [train[i] for i in pick]
        c = np.lib.format.open_memmap(cal, mode="w+", dtype=np.float32, shape=(len(names), 3, *HW))
        for i, n in enumerate(names):
            c[i] = normalize(load_u8(n))
        c.flush()
        Path("data/splits").mkdir(parents=True, exist_ok=True)
        Path("data/splits/voc_calib.txt").write_text("\n".join(names) + "\n")
        Path("data/splits/voc_eval.txt").write_text("\n".join(ids("val")) + "\n")
    sample = art / "sample_lraspp_mnv3.npy"
    if not sample.exists():
        u8 = np.load(ev, mmap_mode="r")
        np.save(sample, np.stack([normalize(np.asarray(u8[i])) for i in range(32)]))


def load_eval(art="artifacts"):
    art = Path(art)
    return (np.load(art / "cache_voc_val_u8.npy", mmap_mode="r"),
            np.load(art / "cache_voc_val_mask.npy", mmap_mode="r"),
            json.loads((art / "cache_voc_val_meta.json").read_text())["ids"])


def confusion(pred, gt, n=NUM_CLASSES):
    k = gt != 255
    return np.bincount(n * gt[k].astype(np.int64) + pred[k].astype(np.int64), minlength=n * n).reshape(n, n)


def metrics(conf):
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    present = conf.sum(1) > 0
    iou = tp / np.maximum(tp + fp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"mIoU": float(iou[present].mean()), "mF1": float(f1[present].mean()),
            "pixel_acc": float(tp.sum() / max(conf.sum(), 1))}
