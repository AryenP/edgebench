"""Gate G1: FP32 ONNX (ORT CPU) vs PyTorch on 50 eval images.

Pass = max abs diff < 1e-3 on the raw head output and identical detections
(same count, same classes, boxes within 0.01 px, scores within 1e-4) at a
visualisation threshold of 0.25. Writes results/env/gate_g1.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from edgebench.data import coco


def load_torch():
    from yolox.exp import get_exp
    exp = get_exp(None, "yolox-s")
    model = exp.get_model()
    ckpt = torch.load("weights/yolox_s.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.head.decode_in_inference = False
    return model


def main():
    ids = coco.read_split("eval")[:50]
    model = load_torch()
    sess = ort.InferenceSession("artifacts/yolox_s.fp32.onnx", providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    max_diff, det_same = 0.0, True
    for iid in ids:
        x, r = coco.preproc(coco.load_image(iid))
        with torch.no_grad():
            pt = model(torch.from_numpy(x[None])).numpy()
        ox = sess.run(None, {iname: x[None]})[0]
        max_diff = max(max_diff, float(np.abs(pt - ox).max()))
        a = coco.postprocess(pt[0], r, conf_thr=0.25)
        b = coco.postprocess(ox[0], r, conf_thr=0.25)
        same = (len(a[0]) == len(b[0]) and np.array_equal(a[2], b[2])
                and (len(a[0]) == 0 or (np.abs(a[0] - b[0]).max() < 0.01 and np.abs(a[1] - b[1]).max() < 1e-4)))
        det_same &= bool(same)
    res = {"gate": "G1", "n_images": len(ids), "max_abs_diff": max_diff,
           "detections_identical": det_same, "passed": bool(max_diff < 1e-3 and det_same),
           "torch": torch.__version__, "onnxruntime": ort.__version__}
    Path("results/env").mkdir(parents=True, exist_ok=True)
    Path("results/env/gate_g1.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
