# Method

Everything here describes what was actually run to produce `results/results.csv`. Where the
run deviated from the original plan, the deviation is listed in [Deviations](#deviations).

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, 12 GB, driver 621.47 (Windows host) |
| CPU / RAM | AMD Ryzen 7 7700 (8C/16T), 31.2 GB; WSL2 limited to 12 logical CPUs and 20 GB |
| Host OS | Windows 11 Pro build 26300, WSL 2.7.12, kernel 6.18.33.2, distro Ubuntu 26.04 |
| Bench container | `nvcr.io/nvidia/tensorrt:26.05-py3` + `docker/Dockerfile.bench` (Ubuntu 24.04, Python 3.12) |
| TensorRT | 10.16.1.11 (CUDA 13.2, cuDNN 9.22) |
| ONNX Runtime | onnxruntime-gpu 1.32.0 (TensorRT EP, CUDA EP, CPU EP) |
| Quantization | NVIDIA ModelOpt 0.48.1 in an isolated venv (`/opt/quant`, its own onnxruntime-gpu 1.30.0) |
| Export | PyTorch 2.15.0, torchvision 0.29.2, ONNX opset 17 (ModelOpt raises Q/DQ models to opset 19) |
| Phones | Samsung Galaxy S25 (Snapdragon 8 Elite) and Galaxy S22 (Snapdragon 8 Gen 1) via Qualcomm AI Hub, `qai-hub` 0.60.0, TFLite runtime, NPU |

The exact captured values are in `results/env/env.json`; the four GPU pass-through checks are in
`results/env/gpu_check.txt`. No Linux NVIDIA driver is installed inside WSL.

## Models and data

| | Detection | Segmentation |
|---|---|---|
| Model | YOLOX-s (Megvii, Apache-2.0), official `yolox_s.pth` | torchvision LRASPP-MobileNetV3-Large, `COCO_WITH_VOC_LABELS_V1` weights |
| Input | 1×3×640×640, BGR, 0–255, letterbox (pad 114) | 1×3×520×520, RGB, ImageNet normalisation |
| Data | COCO val2017 (5,000 images, 36,781 annotations) | Pascal VOC 2012 `val` (1,449 images), resized to 520×520 |
| Calibration | 500 images (seeded split, seed 0) | 300 images from VOC `train` |
| Evaluation | the other 4,500 images | all 1,449 val images |
| Metric | COCO mAP50-95 and mAP50 (pycocotools), conf 0.001, class-aware NMS IoU 0.65 | mIoU and mean F1 over 21 classes |

Calibration and evaluation images never overlap. The split files are in `data/splits/`; SHA-256
of every downloaded archive and weight file is in `results/env/data.json`. No dataset images or
weights are in the repository; `make data` fetches them.

**Reference check.** FP32 ONNX on all 5,000 val images reproduces the published YOLOX-s number
(see Table 1 footers and `results/results.csv`, split `all`), which validates the pre- and
post-processing before any optimisation is measured.

## Pipeline

1. **Export** PyTorch → ONNX (opset 17, static batch 1 / 8 / 32, decode-in-head for YOLOX).
2. **Gate G1 — export fidelity.** ONNX Runtime CPU output vs PyTorch on 50 images: max abs
   difference and identical detections (YOLOX) / argmax agreement (LRASPP). Results in
   `results/env/gate_g1*.json`. Nothing downstream runs if G1 fails.
3. **FP16**: ModelOpt AutoCast with `--keep_io_types`.
4. **INT8**: ModelOpt explicit Q/DQ (`--quantize_mode int8 --high_precision_dtype fp16`),
   entropy calibration by default. Variants: max calibration; head kept in FP16
   (`--nodes_to_exclude "/head/.*"`); for LRASPP also squeeze-excite blocks in FP16.
5. **Engines**: `trtexec --stronglyTyped` for every ONNX file (the ONNX file fully determines
   precision; TensorRT is not allowed to pick). FP32 is built twice: default (TF32 allowed) and
   `--noTF32`.
6. **Gate G2 — engine fidelity.** Each engine is scored on the evaluation split with the same
   pre/post-processing as the FP32 ONNX reference. An INT8 engine may be the headline only if it
   loses ≤ 3 mAP; otherwise the head-FP16 variant is the headline. Paired-bootstrap 95% CIs
   (1,000 resamples over images) are reported for every ΔAP in Table 3.
7. **CPU INT8**: ONNX Runtime `quantize_static` (QDQ, per-channel, symmetric S8S8, entropy) on
   the same calibration images, for the CPU EP only.
8. **Snapdragon**: AI Hub quantize job (w8a8, first 200 calibration images) → compile job
   (TFLite, NPU) → 3 profile jobs per configuration → inference jobs on 200 evaluation images
   for on-device accuracy.

## Latency protocol

- **Scopes.** S1 = model compute with input and output tensors already on the device.
  S2 = S1 + host→device and device→host copies. S3 = JPEG decode + preprocess + S2 + NMS.
  Tables state the scope; the headline tables are S1.
- **Per process:** warm-up of at least 2 s *and* at least 200 inferences, then 1,000 timed
  inferences (trtexec: 20 s of timed inferences). p50 / p90 / p99 / min / mean are stored; every
  per-iteration time is kept in `results/raw/times/`.
- **Repeats:** 3 fresh processes per configuration. A table cell is the **median of the three
  p50s, with the min–max of the three p50s in brackets**.
- **GPU state:** SM clock, temperature and power are sampled (NVML) at the start and end of each
  run and stored in the row. Clocks are **not locked** (`nvidia-smi -lgc` needs an admin shell).
  A repeat whose end-of-run SM clock deviates more than 5% from the median of its three repeats
  is discarded and the cell is marked `*`.
- **Noise rule.** A configuration whose three p50s spread by more than 10% is re-measured in a
  quiet window; every discarded set is logged in `results/raw/logs/discarded_noisy_runs.jsonl`.
- **Timers.** TensorRT Python: CUDA events on the inference stream (S1), `perf_counter` around
  copies + enqueue + stream sync (S2). ONNX Runtime: IO binding with device-resident OrtValues,
  `perf_counter` around `run_with_iobinding` + `synchronize_outputs`. trtexec: its reported
  "GPU Compute Time" with `--noDataTransfers --useSpinWait --useCudaGraph`.
- **ONNX Runtime providers.** Sessions are created with CPU fallback disabled
  (`session.disable_cpu_ep_fallback=1`), so a TensorRT EP or CUDA EP number cannot silently be a
  CPU number (`results/env/check_a.json`).
- **CPU EP.** Intra-op threads = physical cores visible to WSL (recorded per row in `threads`), FP32 and ORT-quantized INT8.

### Two TensorRT numbers, and why

At batch 1 a 640×640 YOLOX-s engine needs under 1 ms of GPU time, which is the same order as
the cost of launching ~150 kernels from the host and of the OS waking the thread that waits for
the result. The same engine file therefore gives different S1 numbers depending on how it is
driven:

- *plain enqueue* (`execute_async_v3`, blocking sync) — what most application code does;
- *CUDA graph + spin-wait* — the engine's launches are captured once and replayed with one
  `cudaGraphLaunch`, and the host thread busy-waits. This is what `trtexec --useCudaGraph
  --useSpinWait` measures.

Both are reported (Table 6). The CUDA-graph Python harness reproduces trtexec to within about
1%, which is the cross-check that the harness timing is right; the plain-enqueue column is the
honest number for an application that does not use CUDA graphs, and it is also noisier (its
spread is shown, not hidden).

## Snapdragon protocol

- AI Hub reports `estimated_inference_time` = the **minimum** over the on-device iterations of a
  job. Table 4 gives that minimum (median over 3 jobs, with the min–max over jobs) and separately
  the median of `all_inference_times`. A minimum is not comparable to a GPU p50 unless labelled.
- Layer placement (NPU / GPU / CPU) is read from each profile's `execution_detail`.
- On-device accuracy: 200 evaluation images are run through the compiled model on the device
  (inference jobs), post-processed on the host with the same code, and compared with the FP32
  ONNX model on the same 200 images. This is a functional check, not a full-val number.
- Qualcomm's published model-card latencies appear in Table 4 only as an external reference
  column. They were not measured here.
- Every job URL is listed in `results/raw/hub_jobs.csv`.

## Deviations

| Planned | Actual | Why |
|---|---|---|
| Ubuntu 24.04 WSL distro | Existing Ubuntu 26.04 distro; all measurement happens inside the Ubuntu 24.04 NGC container | Did not replace the user's distro |
| Project segmentation model (U-Net) | torchvision LRASPP-MobileNetV3-Large on Pascal VOC 2012 | Fallback chosen; no private data or weights in the repo |
| ModelOpt in the bench environment | ModelOpt in its own venv inside the image | `nvidia-modelopt[onnx]` 0.48 pins an onnxruntime-gpu older than the 1.32 under test |
| PyTorch baseline from the NGC PyTorch image | PyTorch 2.15 (CUDA build) from the ModelOpt venv | Same GPU and driver; avoids a second 20 GB image. cuDNN autotune on, channels-last off |
| 500 calibration images at every batch size | 500 at batch 1, 496 at batch 8, 480 at batch 32 | ModelOpt needs the calibration count to be a multiple of the batch size |
| ORT CPU quantizer fed 500 images in one call | Same 500 images, fed to the histogram calibrator in chunks of 8 | ORT's entropy calibrator holds all intermediate tensors in RAM; one call exceeded 20 GB |
| GPU clocks locked | Unlocked, logged, drift rule above | Locking needs an elevated shell |
| AI Hub w8a8 calibration on 500 images | First 200 calibration images | Upload size / job time |
| TensorRT 11 column | Latency only (trtexec, same ONNX files, `scripts/trt11.sh` in `docker/Dockerfile.trt11`) | Accuracy was not re-evaluated on TensorRT 11 engines |
| INT8 by post-training quantization only | Plus quantization-aware training for the segmentation model (`edgebench/quant/qat_seg.py`) | Follow-up to the 4.2 mIoU INT8 loss. Training data: VOC JPEGs outside the validation set, no labels (self-distillation from the FP32 model); validation mIoU used only for reporting |

## Reproduce

```
make setup    # tools venv, bench image, YOLOX source
make data     # COCO val2017, VOC 2012, weights (checksummed)
make bench    # export, gates, quantize, engines, latency, accuracy, AI Hub (needs your own AI Hub token)
make report   # results.csv -> tables, plots, README/doc tables
```

`make bench` is idempotent: finished rows in `results/raw/rows/` are skipped, so an interrupted
run resumes.
