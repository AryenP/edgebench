"""Scope S3 with the host-side stages moved onto the GPU.

The CPU pipeline (edgebench.bench.e2e) spends more time in JPEG decode, letterbox and NMS
than in the network. This variant keeps every tensor on the device between decode and the
final boxes:

  pipeline=gpu     nvJPEG decode (torchvision.io.decode_jpeg, device="cuda")
                   -> bilinear letterbox on GPU, written straight into the engine's input buffer
                   -> engine (CUDA graph, spin-wait; same runner as S1/S3)
                   -> grid decode + class-aware NMS on GPU (torchvision.ops.batched_nms)
                   -> one small D2H copy of the kept boxes
  pipeline=hybrid  cv2 decode on the CPU, raw HWC uint8 uploaded, the rest as above

All GPU work is enqueued on the runner's stream (torch.cuda.ExternalStream), so one image is
one ordered queue with a single synchronisation at the final .cpu().

GPU resize and nvJPEG are not bit-identical to cv2, so `--eval` re-scores mAP on the eval
split with this exact pipeline (conf 0.001) and the row is reported next to the CPU-pipeline
number; a latency row without that accuracy row should not be quoted.

Runs in the bench image's /opt/quant venv (CUDA PyTorch) with the container's system
TensorRT appended to sys.path: scripts/bench_e2e_gpu.sh.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _p in ("/usr/local/lib/python3.12/dist-packages", "/usr/lib/python3/dist-packages"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)  # tensorrt lives in the system interpreter; venv packages keep priority

import cv2
import numpy as np

from edgebench.bench import gpu_state
from edgebench.bench.latency import stats
from edgebench.data import coco
from edgebench.runners.trt_graph_runner import TrtGraphRunner  # sets spin-wait before any CUDA context
from edgebench.runners.trt_runner import _ck, cudart

H, W = coco.INPUT_HW


class _DevBuf:
    """Expose a raw cudaMalloc pointer to torch without a copy."""

    def __init__(self, ptr, shape, dtype):
        self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": np.dtype(dtype).str,
                                         "data": (int(ptr), False), "version": 3, "strides": None}


class GpuPipeline:
    def __init__(self, plan, pipeline, conf_thr, nms_thr=0.65):
        self.r = TrtGraphRunner(plan)
        import torch
        import torch.nn.functional as F
        import torchvision
        from torchvision.io import ImageReadMode, decode_jpeg
        from torchvision.ops import batched_nms
        self.torch, self.F, self.decode_jpeg, self.nms, self.RGB = torch, F, decode_jpeg, batched_nms, ImageReadMode.RGB
        self.versions = f"torch {torch.__version__} torchvision {torchvision.__version__}"
        self.pipeline, self.conf_thr, self.nms_thr = pipeline, conf_thr, nms_thr
        self.stream = torch.cuda.ExternalStream(int(self.r.stream))
        b_in, b_out = self.r.bufs[self.r.inputs[0]], self.r.bufs[self.r.outputs[0]]
        with torch.cuda.stream(self.stream):
            self.t_in = torch.as_tensor(_DevBuf(b_in["dptr"], b_in["shape"], b_in["dtype"]), device="cuda")
            self.t_out = torch.as_tensor(_DevBuf(b_out["dptr"], b_out["shape"], b_out["dtype"]), device="cuda")
            g, s = coco._grids((H, W))
            self.grid = torch.from_numpy(g[0]).cuda()
            self.stride = torch.from_numpy(s[0]).cuda()
        self.nvjpeg_fallbacks = 0
        self.sync_stages = False
        self.stage_ms = None

    def _sync(self):
        if self.sync_stages:
            _ck(cudart.cudaStreamSynchronize(self.r.stream))
        return time.perf_counter()

    def __call__(self, blob_np, blob_t):
        """blob_np: np.uint8 file bytes; blob_t: the same bytes as a CPU torch tensor.
        Returns (dets[N,6] on CPU: x1,y1,x2,y2,score,cls in original image pixels, ratio)."""
        torch, F = self.torch, self.F
        with torch.cuda.stream(self.stream), torch.no_grad():
            t0 = time.perf_counter()
            img = None
            if self.pipeline == "gpu":
                try:
                    img = self.decode_jpeg(blob_t, device="cuda", mode=self.RGB)  # CHW uint8 RGB
                    bgr = img.flip(0)
                except RuntimeError:
                    self.nvjpeg_fallbacks += 1
            if img is None:  # hybrid, or an image nvJPEG refused (e.g. CMYK)
                hwc = cv2.imdecode(blob_np, cv2.IMREAD_COLOR)  # HWC uint8 BGR
                bgr = torch.from_numpy(hwc).cuda(non_blocking=True).permute(2, 0, 1)
            t1 = self._sync()
            h, w = int(bgr.shape[1]), int(bgr.shape[2])
            ratio = min(H / h, W / w)
            nh, nw = int(h * ratio), int(w * ratio)
            res = F.interpolate(bgr[None].float(), size=(nh, nw), mode="bilinear", align_corners=False)
            res = res.round_().clamp_(0, 255)  # cv2.resize on uint8 returns rounded uint8
            self.t_in.fill_(114.0)
            self.t_in[0, :, :nh, :nw] = res[0].to(self.t_in.dtype)
            t2 = self._sync()
            _ck(cudart.cudaGraphLaunch(self.r.graph_exec, self.r.stream))
            t3 = self._sync()
            p = self.t_out[0].float()
            cls_score, cls_idx = p[:, 5:].max(1)
            scores = p[:, 4] * cls_score
            m = scores >= self.conf_thr
            p, scores, cls_idx = p[m], scores[m], cls_idx[m]
            xy = (p[:, :2] + self.grid[m]) * self.stride[m]
            wh = torch.exp(p[:, 2:4]) * self.stride[m]
            boxes = torch.cat((xy - wh / 2, xy + wh / 2), 1)
            keep = self.nms(boxes, scores, cls_idx, self.nms_thr)
            out = torch.cat((boxes[keep] / ratio, scores[keep, None], cls_idx[keep, None].float()), 1).cpu()
            t4 = time.perf_counter()  # .cpu() synchronised the stream
        self.stage_ms = ((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3, (t4 - t0) * 1e3)
        return out.numpy(), ratio


def bench(a):
    ids = coco.read_split("eval")[: a.n]
    blobs = [np.frombuffer(coco.img_path(i).read_bytes(), np.uint8) for i in ids]
    pipe = GpuPipeline(a.path, a.pipeline, conf_thr=0.25)
    torch = pipe.torch
    blobs_t = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in blobs]
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    gs = gpu_state.snapshot()
    total, ndet = [], []
    for k, (bn, bt) in enumerate(zip(blobs, blobs_t)):  # headline pass: one sync per image
        dets, _ = pipe(bn, bt)
        if k >= a.warm:
            total.append(pipe.stage_ms[4])
            ndet.append(len(dets))
    ge = gpu_state.snapshot()
    pipe.sync_stages = True  # second pass only for the per-stage breakdown (adds sync overhead)
    S = {k: [] for k in ("decode", "pre", "infer", "post")}
    for k, (bn, bt) in enumerate(zip(blobs, blobs_t)):
        pipe(bn, bt)
        if k >= a.warm:
            for name, v in zip(S, pipe.stage_ms):
                S[name].append(v)
    st = stats(total)
    scope = "S3-gpu" if a.pipeline == "gpu" else "S3-hybrid"
    tag = f"yolox_s.trt_python_graph.{a.precision}{('.' + a.variant) if a.variant else ''}.b1"
    raw = Path("results/raw")
    np.save(raw / "times" / f"{tag}.{scope}.r{a.repeat}.npy", np.array(total, dtype=np.float32))
    r = pipe.r
    row = {"model": "yolox_s", "backend": "trt_python_graph", "backend_version": r.version, "precision": a.precision,
           "variant": a.variant, "batch": 1, "scope": scope, "device": "RTX 4070", "n_iters": len(total),
           "repeat": a.repeat, **st, "throughput_ips": 1e3 / st["p50_ms"], "gpu_mem_mb": None,
           "artifact_mb": os.path.getsize(a.path) / 2**20, "metric": "", "metric_value": None, "eval_n": None,
           "clocks_locked": "no", "sm_clock_mhz": gs.get("sm_clock_mhz"), "sm_clock_end_mhz": ge.get("sm_clock_mhz"),
           "s3_decode_p50_ms": float(np.median(S["decode"])), "s3_pre_p50_ms": float(np.median(S["pre"])),
           "s3_infer_p50_ms": float(np.median(S["infer"])), "s3_post_p50_ms": float(np.median(S["post"])),
           "s3_mean_dets": float(np.mean(ndet)), "nvjpeg_fallbacks": pipe.nvjpeg_fallbacks,
           "job_id": "", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "notes": f"{scope}: {'nvJPEG' if a.pipeline == 'gpu' else 'cv2'} decode + GPU letterbox + engine + GPU NMS(conf 0.25) + D2H of kept boxes; "
                    f"stage medians from a second pass with per-stage sync; {pipe.versions}; " + r.fallback_note}
    (raw / "rows" / f"lat.{tag}.{scope}.r{a.repeat}.json").write_text(json.dumps(row, indent=1))
    print(f"{tag} {scope} r{a.repeat}: total p50={st['p50_ms']:.3f} decode={row['s3_decode_p50_ms']:.3f} pre={row['s3_pre_p50_ms']:.3f} "
          f"infer={row['s3_infer_p50_ms']:.3f} post={row['s3_post_p50_ms']:.3f} ms dets/img={row['s3_mean_dets']:.1f} "
          f"nvjpeg_fallbacks={pipe.nvjpeg_fallbacks}")


def evaluate(a):
    from pycocotools.coco import COCO
    from edgebench.eval.coco_eval import score
    ids = coco.read_split("eval")
    if a.limit:
        ids = ids[: a.limit]
    pipe = GpuPipeline(a.path, a.pipeline, conf_thr=0.001)
    torch = pipe.torch
    dets = []
    for iid in ids:
        raw_bytes = coco.img_path(iid).read_bytes()
        out, _ = pipe(np.frombuffer(raw_bytes, np.uint8), torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8))
        dets += coco.to_coco_dets(iid, out[:, :4], out[:, 4], out[:, 5])
    backend = "trt_gpu_pipeline" if a.pipeline == "gpu" else "trt_hybrid_pipeline"
    tag = f"yolox_s.{backend}.{a.precision}{('.' + a.variant) if a.variant else ''}.eval"
    raw = Path("results/raw")
    (raw / "dets").mkdir(parents=True, exist_ok=True)
    (raw / "dets" / f"dets_{tag}.json").write_text(json.dumps(dets))
    res, _ = score(COCO(str(coco.ANN)), dets, ids)
    row = {"model": "yolox_s", "backend": backend, "backend_version": pipe.r.version, "precision": a.precision,
           "variant": a.variant, "batch": 1, "scope": "accuracy", "device": "RTX 4070", "eval_n": len(ids),
           "split": "eval", "nvjpeg_fallbacks": pipe.nvjpeg_fallbacks, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "notes": f"mAP through the GPU pre/post pipeline (conf 0.001); {pipe.versions}"}
    for metric, v in (("mAP50-95", res["AP"]), ("mAP50", res["AP50"])):
        (raw / "rows" / f"acc.{tag}.{metric}.json").write_text(json.dumps({**row, "metric": metric, "metric_value": v}, indent=1))
    print(f"{tag}: AP={res['AP']*100:.2f} AP50={res['AP50']*100:.2f} n={len(ids)} nvjpeg_fallbacks={pipe.nvjpeg_fallbacks}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--path", required=True)
    ap.add_argument("--pipeline", choices=["gpu", "hybrid"], default="gpu")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--n", type=int, default=1050)
    ap.add_argument("--warm", type=int, default=50)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    evaluate(a) if a.eval else bench(a)
