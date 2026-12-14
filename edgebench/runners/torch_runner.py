"""PyTorch eager GPU baseline (FP32 and autocast FP16), batch 1. Baseline only.

Timed like the other backends: device-resident input, CUDA-synchronised wall clock,
warm-up >= 2 s and >= 200 iterations, 1,000 timed iterations, one fresh process per repeat.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from edgebench.bench import gpu_state
from edgebench.bench.latency import run, stats


def load(model_key):
    if model_key == "yolox_s":
        from yolox.exp import get_exp
        m = get_exp(None, "yolox-s").get_model()
        m.load_state_dict(torch.load("weights/yolox_s.pth", map_location="cpu", weights_only=False)["model"])
        m.head.decode_in_inference = False
        return m.eval(), "artifacts/cache_eval_u8.npy"
    import torchvision
    w = torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    net = torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=w).eval()

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net  # registered so .cuda() moves it

        def forward(self, x):
            return self.net(x)["out"]
    return Wrap().eval(), "artifacts/sample_lraspp_mnv3.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolox_s")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    g0 = gpu_state.snapshot()
    model, inp = load(a.model)
    model = model.cuda()
    x = torch.from_numpy(np.ascontiguousarray(np.load(inp, mmap_mode="r")[:1]).astype(np.float32)).cuda()

    def step():
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=a.precision == "fp16"):
            model(x)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3
    step()
    g1 = gpu_state.snapshot()
    gs = gpu_state.snapshot()
    ms, warm = run(step, a.iters)
    ge = gpu_state.snapshot()
    st = stats(ms)
    tag = f"{a.model}.torch_eager.{a.precision}.b1"
    raw = Path("results/raw")
    (raw / "rows").mkdir(parents=True, exist_ok=True)
    (raw / "times").mkdir(parents=True, exist_ok=True)
    np.save(raw / "times" / f"{tag}.S1.r{a.repeat}.npy", ms)
    row = {"model": a.model, "backend": "torch_eager", "backend_version": torch.__version__, "precision": a.precision,
           "variant": "autocast" if a.precision == "fp16" else "", "batch": 1, "scope": "S1", "device": "RTX 4070",
           "n_iters": a.iters, "repeat": a.repeat, **st, "throughput_ips": 1e3 / st["p50_ms"],
           "gpu_mem_mb": (g1.get("mem_used_mb") or 0) - (g0.get("mem_used_mb") or 0), "artifact_mb": None,
           "metric": "", "metric_value": None, "eval_n": None,
           "clocks_locked": os.environ.get("EDGEBENCH_CLOCKS_LOCKED", "no"),
           "sm_clock_mhz": gs.get("sm_clock_mhz"), "sm_clock_end_mhz": ge.get("sm_clock_mhz"),
           "temp_start_c": gs.get("temp_c"), "temp_end_c": ge.get("temp_c"), "warmup_iters": warm,
           "job_id": "", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "notes": f"cudnn.benchmark=True; TF32 matmul={torch.backends.cuda.matmul.allow_tf32} conv={torch.backends.cudnn.allow_tf32}"}
    (raw / "rows" / f"lat.{tag}.S1.r{a.repeat}.json").write_text(json.dumps(row, indent=1))
    print(f"{tag} r{a.repeat}: p50={st['p50_ms']:.3f} ms min={st['min_ms']:.3f}")


if __name__ == "__main__":
    main()
