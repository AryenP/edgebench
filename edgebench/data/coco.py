"""COCO data + YOLOX pre/post-processing, numpy/cv2 only (no torch, no yolox import).

Preprocessing mirrors yolox.data.data_augment.preproc: letterbox to 640 (top-left
anchored), pad value 114, BGR, CHW float32, no /255, no mean/std.
Post-processing mirrors yolox.utils.demo_postprocess (grid decode) followed by the
YOLOX eval postprocess: one class per box (argmax), score = obj * cls, class-aware NMS.
"""
import json
from pathlib import Path

import cv2
import numpy as np

import os

# /data inside the containers, ~/data in the WSL tools venv; override with EDGEBENCH_DATA.
_DATA = Path(os.environ.get("EDGEBENCH_DATA") or ("/data" if Path("/data/coco").exists() else Path.home() / "data"))
COCO_ROOT = _DATA / "coco"
ANN = COCO_ROOT / "annotations" / "instances_val2017.json"
IMG_DIR = COCO_ROOT / "val2017"
INPUT_HW = (640, 640)

# 80 contiguous class indices -> non-contiguous COCO category ids.
COCO_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
            27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51,
            52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77,
            78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
assert len(COCO_IDS) == 80


def read_split(name, root="data/splits"):
    return [int(x) for x in Path(root, f"coco_{name}.txt").read_text().split()]


def img_path(image_id):
    return IMG_DIR / f"{image_id:012d}.jpg"


def preproc_u8(img, input_hw=INPUT_HW):
    """Letterbox to uint8 CHW BGR. Returns (chw_uint8, ratio)."""
    h, w = input_hw
    padded = np.full((h, w, 3), 114, dtype=np.uint8)
    r = min(h / img.shape[0], w / img.shape[1])
    resized = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)),
                         interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)), r


def preproc(img, input_hw=INPUT_HW):
    chw, r = preproc_u8(img, input_hw)
    return chw.astype(np.float32), r


def load_image(image_id):
    img = cv2.imread(str(img_path(image_id)))
    assert img is not None, img_path(image_id)
    return img


_GRID_CACHE = {}


def _grids(input_hw):
    if input_hw not in _GRID_CACHE:
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = input_hw[0] // s, input_hw[1] // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            strides.append(np.full((1, g.shape[1], 1), s))
        _GRID_CACHE[input_hw] = (np.concatenate(grids, 1).astype(np.float32),
                                 np.concatenate(strides, 1).astype(np.float32))
    return _GRID_CACHE[input_hw]


def decode(raw, input_hw=INPUT_HW):
    """raw: (B, 8400, 85) head output (obj/cls already sigmoid). Returns decoded copy."""
    grids, strides = _grids(input_hw)
    out = raw.astype(np.float32, copy=True)
    out[..., :2] = (out[..., :2] + grids) * strides
    out[..., 2:4] = np.exp(out[..., 2:4]) * strides
    return out


def nms(boxes, scores, iou_thr):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-12)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def postprocess(raw_one, ratio, conf_thr=0.001, nms_thr=0.65, input_hw=INPUT_HW):
    """raw_one: (8400, 85). Returns (boxes_xyxy in original image px, scores, class_idx)."""
    pred = decode(raw_one[None], input_hw)[0]
    cls_idx = pred[:, 5:].argmax(1)
    scores = pred[:, 4] * pred[np.arange(pred.shape[0]), 5 + cls_idx]
    m = scores >= conf_thr
    pred, cls_idx, scores = pred[m], cls_idx[m], scores[m]
    if pred.shape[0] == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
    boxes = np.empty((pred.shape[0], 4), np.float32)
    boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2
    boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2
    boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2
    boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2
    # class-aware NMS via per-class coordinate offset
    off = cls_idx[:, None].astype(np.float32) * (max(input_hw) + 1.0) * 2
    keep = nms(boxes + off, scores, nms_thr)
    return boxes[keep] / ratio, scores[keep], cls_idx[keep]


def to_coco_dets(image_id, boxes, scores, cls_idx):
    out = []
    for b, s, c in zip(boxes, scores, cls_idx):
        out.append({"image_id": int(image_id), "category_id": COCO_IDS[int(c)],
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(s)})
    return out


def build_cache(split, out_prefix, root="data/splits"):
    """Preprocess a split once into a uint8 memmap (N,3,640,640) + ratios + ids."""
    ids = read_split(split, root)
    path = Path(f"{out_prefix}_u8.npy")
    if path.exists() and Path(f"{out_prefix}_meta.json").exists():
        return
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(ids), 3, *INPUT_HW))
    ratios = []
    for i, iid in enumerate(ids):
        arr[i], r = preproc_u8(load_image(iid))
        ratios.append(r)
    arr.flush()
    Path(f"{out_prefix}_meta.json").write_text(json.dumps({"ids": ids, "ratios": ratios}))


def load_cache(out_prefix):
    meta = json.loads(Path(f"{out_prefix}_meta.json").read_text())
    arr = np.load(f"{out_prefix}_u8.npy", mmap_mode="r")
    return arr, meta["ids"], meta["ratios"]
