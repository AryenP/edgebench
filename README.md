# EdgeBench

A reproducible benchmark that takes two vision models from PyTorch to ONNX to FP32 / FP16 /
INT8 and measures them on **TensorRT**, **ONNX Runtime** (TensorRT, CUDA and CPU providers) and
**two Snapdragon phones** (Qualcomm AI Hub): latency, throughput, memory, engine size and
accuracy, with the method written down and every table generated from one CSV.

<!-- BEGIN:table0 -->
| YOLOX-s, 640×640, batch 1 | p50 latency (ms) | vs PyTorch eager | COCO mAP50-95 |
|---|---|---|---|
| PyTorch eager FP32, RTX 4070 | 5.36 (5.19–5.39) | 1.0× | 40.48 |
| TensorRT FP32 | 2.27 (2.27–2.27) | 2.4× | 40.48 |
| TensorRT FP16 | 0.94 (0.94–0.94) | 5.7× | 40.47 |
| TensorRT INT8 (Q/DQ, head FP16) | 0.81 (0.81–0.81) | 6.6× | 40.18 |
| TensorRT INT8 (Q/DQ, entropy) | 0.73 (0.73–0.73) | 7.4× | 39.77 |
| Snapdragon 8 Elite NPU (Galaxy S25), w8a8, Focus→conv export | 0.98 (0.98–0.99) min-of-runs | — | 43.3 on 200 images (FP32: 45.1) |
| Snapdragon 8 Elite NPU (Galaxy S25), w8a8, stock export | 5.52 (5.48–5.52) min-of-runs | — | 43.8 on 200 images (FP32: 45.1) |
| Snapdragon 8 Gen 1 NPU (Galaxy S22), w8a8, Focus→conv export | 2.35 (2.32–2.37) min-of-runs | — | 43.8 on 200 images (FP32: 45.1) |

GPU rows: scope S1 (model compute, tensors on device), median of 3 fresh-process p50s (min–max), mAP on 4,500 COCO val2017 images not used for calibration. Phone rows: Qualcomm AI Hub's statistic (minimum over on-device runs), median over 3 jobs.
<!-- END:table0 -->

![Latency by backend and precision](results/plots/latency_by_backend.png)

**Reproduce:** `make setup && make data && make bench && make report`

![60-second demo](docs/demo.gif)

## What it found

1. **FP16 is the free win.** TensorRT FP16 is 2.4× faster than TensorRT FP32 and 5.7× faster
   than PyTorch eager, with no measurable accuracy change (−0.01 AP, 95% CI −0.04 to +0.01).
2. **INT8 underdelivers at batch 1.** INT8 is only 1.29× faster than FP16 at batch 1 but 1.61×
   at batch 32. The per-layer profile shows why: convolutions are overhead-bound at batch 1,
   and precision boundaries add Reformat layers (30% of INT8 engine time vs 20% for FP16).
   Full analysis: [docs/WRITEUP.md](docs/WRITEUP.md).
3. **One export change made the phone 5× faster.** The stock YOLOX export ran entirely on the
   Snapdragon NPU yet was far slower than expected; the per-layer profile showed the four
   strided slices of the Focus stem dominating. Replacing Focus with an exactly equivalent 2×2
   stride-2 convolution (max output difference 0.0) cut Galaxy S25 latency from 9.3 ms to
   3.1 ms (float) and from 5.5 ms to 0.98 ms (8-bit).
4. **On a depthwise model, fewer INT8 layers is faster, and training does not rescue INT8.**
   For LRASPP-MobileNetV3 the full INT8 engine is slower than FP16 and loses 4.2 mIoU; leaving
   squeeze-excite blocks in FP16 is both faster and more accurate. Quantization-aware training
   brings the loss down to 0.7 mIoU, but only with a Q/DQ layout that TensorRT runs slower than
   FP32; at the fast layout it recovers about one point. FP16 stays the best row (Table 7).
5. **How you call the engine matters as much as its precision.** The same engine measured from
   a plain Python loop vs with CUDA graphs and spin-wait differs by more than the FP16→INT8
   gap (Table 6). End to end, the network is under half of the per-image time; moving JPEG
   decode, letterbox and NMS onto the GPU takes FP16 end to end from 4.5 ms to 3.5 ms with the
   same mAP.
6. **A "wrong output" bug was ONNX Runtime rewriting the model.** The quantized segmentation
   model scored mIoU 0.0 on ONNX Runtime's TensorRT provider. Cause: ORT's graph optimizer adds
   46 bias-dequantize nodes that TensorRT's parser rejects, which splits the model into 47
   subgraphs. With the optimizer off the whole model runs on TensorRT and scores 65.0.
<!-- BEGIN:qcfinding -->
7. **Qualcomm's video classifiers run an order of magnitude faster on TFLite after an exact rewrite.** In qai_hub_models' ResNet-(2+1)D compiled for TFLite, 92 of 95 ops run on rank-5 tensors, and each rank-5 `PAD` costs 26–31 ns per output element ([audit](results/raw/qc_video_matrix_r2p1d_stock_tflite_s25_pads.json)); the QNN DLC build of the same model folds that padding into its convolutions and has no `PAD` among its 88 layers. Running each `Conv3d` as one `Conv2d` over neighbouring frames stacked on channels (same weights, same outputs) makes TFLite 12–22× faster in float on Galaxy S25 / S24 / S23, and 48–180× faster in w8a8 on the same phones (Table 8). On Kinetics-400 (100 videos), the rewritten w8a8 models' top-1 and top-5 are within 1 and 2 points of the stock models'. QNN DLC gets slower with the rewritten graph, so it is a TFLite-only change. The same check on Qualcomm's YOLOX recipe found a smaller 1.4–9.7% gain from running the Focus stem as a conv (Table 10).
8. **Qualcomm's Segment Anything encoder runs 10–13× faster on TFLite on Galaxy S23–S25 after an exact rewrite.** In qai_hub_models' MobileSAM encoder on TFLite (Galaxy S25), RESHAPE and FULLY_CONNECTED layers take 576 of 740 ms of layer time: two reshapes that flatten a depthwise conv output, and MLP Linear layers fed rank-3 input. Running each TinyViT block's MLP on the (B, H, W, C) map and flattening after it (same outputs) makes TFLite 13.2× faster on Galaxy S25, 10.8× on S24 and 9.8× on S23. On Galaxy S22, whose stock TFLite run is already 2.1× faster than the S25's, the gain is 9%. The same graph is faster on QNN DLC on all four devices: 14%, 3%, 12%, 32% less time (S25, S24, S23, S22; Table 11).
<!-- END:qcfinding -->

## Results

Method, scopes, gates and deviations: [docs/METHOD.md](docs/METHOD.md). All tables below are
written by `make report` from [`results/results.csv`](results/results.csv); the full set is in
[`results/tables.md`](results/tables.md).

### Table 1 — YOLOX-s, batch 1, RTX 4070
<!-- BEGIN:table1 -->
| Backend | FP32 (TF32) | FP16 | INT8 (entropy) | INT8 (head FP16) | mAP50-95 / mAP50: FP32 → FP16 → INT8 | GPU mem MB (FP16) | Artifact MB FP32 / FP16 / INT8 |
|---|---|---|---|---|---|---|---|
| PyTorch eager `2.15.0+cu132` | 5.36 (5.19–5.39) | 6.83 (6.67–6.85) | N/A | N/A | — → — → — | 255 | — / — / — |
| TensorRT 10 (trtexec) `10.16.1` | 2.27 (2.27–2.27) | 0.94 (0.94–0.94) | 0.73 (0.73–0.73) | 0.81 (0.81–0.81) | 40.5 / 59.3 → 40.5 / 59.3 → 39.8 / 58.8 | — | 42.3 / 20.0 / 10.2 |
| TensorRT 10 (python, CUDA graph + spin-wait) `10.16.1.11` | 2.27 (2.27–2.28) | 0.94 (0.94–0.94) | 0.73 (0.73–0.73) | 0.81 (0.81–0.81) | 40.5 / 59.3 → 40.5 / 59.3 → 39.8 / 58.8 | 239 | 42.3 / 20.0 / 10.2 |
| TensorRT 10 (python, plain enqueue) `10.16.1.11` | 2.60 (2.57–2.63) | 1.33 (1.33–1.85) | 1.78 (1.76–2.99) | 1.98 (1.93–2.00) | 40.5 / 59.3 → 40.5 / 59.3 → 39.8 / 58.8 | 239 | 42.3 / 20.0 / 10.2 |
| TensorRT 11 (trtexec) `11.5.0` | 2.28 (2.27–2.28) | 0.91 (0.91–0.91) | 0.64 (0.64–0.64) | 0.75 (0.75–0.75) | — → — → — | — | 125.6 / 45.6 / 18.9 |
| ORT TensorRT EP `1.32.0` | 2.58 (2.56–2.59) | 1.81 (1.81–1.81) | 1.66 (1.64–1.68) | 1.79 (1.76–1.87) | 40.5 / 59.3 → 40.5 / 59.3 → 39.7 / 58.7 | 263 | 34.3 / 34.3 / 17.5 |
| ORT CUDA EP `1.32.0` | 3.85 (3.78–3.90) | 4.41 (4.39–4.41) | 7.59 (7.53–7.63) | 6.86 (6.84–6.88) | 40.5 / 59.3 → 40.5 / 59.3 → 39.8 / 58.8 | 251 | 34.3 / 17.2 / 17.5 |
| ORT CPU EP `1.32.0` | 52.45 (51.82–52.70) | N/A | 87.00 (86.72–87.52) | N/A | 40.5 / 59.3 → N/A → 37.2 / 56.0 | RSS 202 | 34.3 / — / 9.1 |

TensorRT FP32 with `--noTF32` (true FP32, trtexec): 2.45 (2.45–2.46) ms. Latency = scope S1 (model compute, device-resident tensors), batch 1, ms: median of 3 per-process p50s (min–max of the p50s). `*` = a repeat was discarded for SM-clock drift > 5%.
<!-- END:table1 -->

### Table 2 — batch sweep (TensorRT, FP16 vs INT8)
<!-- BEGIN:table2 -->
| Batch | FP16 img/s | INT8 img/s | INT8/FP16 speedup | FP16 p50 ms | INT8 p50 ms |
|---|---|---|---|---|---|
| 1 | 1066 | 1378 | 1.29× | 0.94 (0.94–0.94) | 0.73 (0.73–0.73) |
| 8 | 1643 | 2519 | 1.53× | 4.87 (4.87–4.87)* | 3.18 (3.18–3.18) |
| 32 | 1604 | 2576 | 1.61× | 19.95 (19.93–19.98)* | 12.42 (12.39–12.43) |
<!-- END:table2 -->

![Batch sweep](results/plots/batch_sweep.png)

### Table 3 — INT8 ablations (calibrator; head in FP16)
<!-- BEGIN:table3 -->
| Variant | AP | ΔAP vs FP32 (95% CI) | p50 ms | # Reformat layers | Reformat share of time | INT8 / FP16 / FP32 layers |
|---|---|---|---|---|---|---|
| FP32 (reference) | 40.48 | — | 2.27 (2.27–2.27) | 98 | 8.8% | 0 / 0 / 260 |
| FP16 | 40.47 | -0.01 (-0.04, +0.01) | 0.94 (0.94–0.94) | 56 | 20.5% | 0 / 164 / 1 |
| INT8 entropy, full | 39.77 | -0.71 (-0.91, -0.53) | 0.73 (0.73–0.73) | 44 | 30.2% | 117 / 32 / 1 |
| INT8 max, full | 38.63 | -1.85 (-2.10, -1.67) | 0.73 (0.73–0.73) | 43 | 29.7% | 117 / 32 / 1 |
| INT8 entropy, head FP16 | 40.18 | -0.30 (-0.49, -0.17) | 0.81 (0.81–0.81) | 68 | 28.9% | 99 / 85 / 1 |
<!-- END:table3 -->

![Accuracy vs latency](results/plots/accuracy_vs_latency.png)
![Layer breakdown](results/plots/layer_breakdown.png)

### Table 4 — Snapdragon (Qualcomm AI Hub)
<!-- BEGIN:table4 -->
| Model | Device | Precision | Latency ms: min (spread over jobs); median | Peak mem MB | Layers NPU / GPU / CPU | On-device accuracy, n=200 (FP32 ONNX, same 200) | Qualcomm published ms |
|---|---|---|---|---|---|---|---|
| lraspp_mnv3 | S22 | float | 11.53 (11.52–11.57); 11.66 | 198 | 131 / 0 / 0 | — | — |
| lraspp_mnv3 | S25 | float | 4.75 (4.75–4.78); 4.81 | 185 | 131 / 0 / 0 | — | — |
| lraspp_mnv3 | S22 | w8a8 | 3.77 (3.73–3.79); 3.88 | 85 | 139 / 0 / 0 | — | — |
| lraspp_mnv3 | S25 | w8a8 | 1.55 (1.54–1.57); 1.61 | 57 | 139 / 0 / 0 | — | — |
| yolox_s | S22 | float | 19.57 (19.57–19.72); 20.58 | 209 | 281 / 0 / 0 | mAP50-95 45.2 (45.1) | — |
| yolox_s | S25 | float | 9.27 (9.12–9.30); 9.71 | 165 | 281 / 0 / 0 | mAP50-95 44.9 (45.1) | 3.86 |
| yolox_s | S22 | w8a8 | 8.06 (8.04–8.13); 8.38 | 78 | 295 / 0 / 0 | mAP50-95 43.5 (45.1) | 2.75 |
| yolox_s | S25 | w8a8 | 5.52 (5.48–5.52); 5.82 | 51 | 295 / 0 / 0 | mAP50-95 43.8 (45.1) | 1.17 |
| yolox_s_focusconv | S22 | float | 12.20 (12.15–12.22); 12.36 | 211 | 277 / 0 / 0 | mAP50-95 45.2 (45.1) | — |
| yolox_s_focusconv | S25 | float | 3.09 (3.08–3.09); 3.13 | 161 | 277 / 0 / 0 | mAP50-95 44.9 (45.1) | — |
| yolox_s_focusconv | S22 | w8a8 | 2.35 (2.32–2.37); 2.41 | 80 | 291 / 0 / 0 | mAP50-95 43.8 (45.1) | — |
| yolox_s_focusconv | S25 | w8a8 | 0.98 (0.98–0.99); 0.99 | 46 | 291 / 0 / 0 | mAP50-95 43.3 (45.1) | — |

AI Hub statistic: minimum over the on-device runs of one job (`estimated_inference_time`); the spread is over 3 jobs; the median is the median of `all_inference_times`. Not comparable to a GPU p50 without that label.
<!-- END:table4 -->

![Snapdragon vs RTX 4070](results/plots/snapdragon_vs_rtx4070.png)

`yolox_s_focusconv` is the same network and weights with the Focus stem expressed as a
convolution. The "Qualcomm published" column is taken from Qualcomm's model card as an outside
reference; it was not measured here.

**Why the stock export is so slow here, and what Qualcomm's own recipe does.** The rows above
compile a channels-first (NCHW) ONNX file. Qualcomm's recipe for this model adds
`--force_channel_last_input`, which removes most of the Focus cost on its own. A follow-up test
on Qualcomm's own YOLOX-s and YOLOX-m with their recipe (72 profile jobs: stock vs Focus→conv,
float and w8a8, Galaxy S25 / S24 / S23, 3 jobs per cell;
[`results/raw/qc_focus_matrix.json`](results/raw/qc_focus_matrix.json),
`edgebench/hub/qc_focus_matrix.py`) found the conv form faster in all 12 cells, but by much
less (Table 10). So there are two fixes for the slow stock export: channel-last input (most of the gain) or the
conv stem (all of it, and independent of input layout). Reported upstream as
[qualcomm/ai-hub-models#386](https://github.com/qualcomm/ai-hub-models/issues/386).

### Table 5 — LRASPP-MobileNetV3-Large (segmentation), batch 1, RTX 4070
<!-- BEGIN:table5 -->
| Backend | FP32 (TF32) | FP16 | INT8 (entropy) | mIoU / mF1: FP32 → FP16 → INT8 | GPU mem MB (FP16) | Artifact MB FP32 / FP16 / INT8 |
|---|---|---|---|---|---|---|
| PyTorch eager `2.15.0+cu132` | 3.59 (3.55–3.60) | 4.78 (4.73–4.80) | N/A | — → — → — | 247 | — / — / — |
| TensorRT 10 (trtexec) `10.16.1` | 1.00 (0.99–1.00) | 0.59 (0.59–0.59) | 0.81 (0.81–0.81) | 69.1 / 80.4 → 69.1 / 80.4 → 64.9 / 77.3 | — | 14.1 / 7.6 / 5.6 |
| TensorRT 10 (python, CUDA graph + spin-wait) `10.16.1.11` | 1.00 (1.00–1.00) | 0.60 (0.60–0.61) | 0.81 (0.81–0.81) | 69.1 / 80.4 → 69.1 / 80.4 → 64.9 / 77.3 | 235 | 14.1 / 7.6 / 5.6 |
| TensorRT 10 (python, plain enqueue) `10.16.1.11` | 1.53 (1.53–2.41) | 1.01 (0.92–1.23) | 2.13 (2.08–2.16) | 69.1 / 80.4 → 69.1 / 80.4 → 64.9 / 77.3 | 235 | 14.1 / 7.6 / 5.6 |
| TensorRT 11 (trtexec) `11.5.0` | 1.02 (1.02–1.02) | 0.60 (0.60–0.60) | 0.66 (0.66–0.66) | — → — → — | — | 82.3 / 77.7 / 85.5 |
| ORT TensorRT EP `1.32.0` | 1.30 (1.29–1.31) | 1.06 (0.94–1.26) | 11.16 (11.16–11.16)* | 69.1 / 80.4 → 69.1 / 80.4 → 0.0 / 0.1 | 257 | 12.3 / 12.3 / 6.5 |
| ORT CUDA EP `1.32.0` | 2.67 (2.64–2.73) | 2.63 (2.62–2.65) | 10.10 (10.01–10.20)* | 69.1 / 80.4 → 69.1 / 80.4 → 58.9 / 72.2 | 247 | 12.3 / 6.2 / 6.5 |
| ORT CPU EP `1.32.0` | 14.09 (14.05–14.40) | N/A | 32.15 (31.97–32.16) | 69.1 / 80.4 → N/A → 44.8 / 59.1 | RSS 185 | 12.3 / — / 3.6 |

Latency = scope S1 (model compute, device-resident tensors), batch 1, ms: median of 3 per-process p50s (min–max of the p50s). `*` = a repeat was discarded for SM-clock drift > 5%.
<!-- END:table5 -->

### Table 6 — measurement scopes
<!-- BEGIN:table6 -->
| Precision | S1 compute (trtexec) | S1 compute (python, CUDA graph) | S1 (python, plain enqueue) | S2 = S1 + H2D/D2H (plain enqueue) | S3 end-to-end (CPU decode + NMS) | S3 stages: decode / preprocess / infer+copies / NMS | S3-gpu (nvJPEG decode, GPU letterbox + NMS) | S3-gpu stages | S3-hybrid (CPU decode, GPU letterbox + NMS) |
|---|---|---|---|---|---|---|---|---|---|
| FP32 | 2.27 (2.27–2.27) | 2.27 (2.27–2.28) | 2.60 (2.57–2.63) | 3.18 (3.12–3.65) | 5.60 (5.59–5.63) | 1.25 / 0.48 / 2.89 / 0.84 | 4.81 (4.68–4.89) | 1.24 / 0.13 / 2.27 / 1.29 | 4.96 (4.72–4.98) |
| FP16 | 0.94 (0.94–0.94) | 0.94 (0.94–0.94) | 1.33 (1.33–1.85) | 2.36 (2.35–2.37) | 4.51 (4.43–4.55) | 1.28 / 0.51 / 1.74 / 0.90 | 3.45 (3.25–3.48) | 1.22 / 0.12 / 1.04 / 0.94 | 3.55 (3.52–3.59)* |
| INT8 entropy | 0.73 (0.73–0.73) | 0.73 (0.73–0.73) | 1.78 (1.76–2.99) | 2.28 (2.26–2.31) | 4.24 (4.00–4.29) | 1.26 / 0.51 / 1.49 / 0.90 | 3.31 (3.26–3.39) | 1.24 / 0.12 / 0.89 / 0.93 | 3.17 (3.16–3.29) |
| INT8 head FP16 | 0.81 (0.81–0.81) | 0.81 (0.81–0.81) | 1.98 (1.93–2.00) | 2.52 (2.51–2.53) | 4.21 (4.12–4.39) | 1.25 / 0.47 / 1.58 / 0.82 | 3.45 (3.24–3.59) | 1.28 / 0.14 / 0.99 / 1.27 | 3.34 (3.27–3.67) |

All ms, batch 1, median of 3 per-process p50s (min–max). S3 = JPEG decode (from RAM) + letterbox + H2D + engine + D2H + decode/NMS at conf 0.25, single host thread, 1,000 COCO images per process. S3-gpu keeps the image on the GPU from nvJPEG decode to NMS (only the JPEG bytes go up and the kept boxes come back); S3-hybrid decodes on the CPU with OpenCV and does the rest on the GPU.
<!-- END:table6 -->

### Table 7 — segmentation INT8 ablations
<!-- BEGIN:table7 -->
| Variant | mIoU | mF1 | ΔmIoU vs FP32 | p50 ms (trtexec) | Reformat share of time | INT8 / FP16 / FP32 layers |
|---|---|---|---|---|---|---|
| FP32 (reference) | 69.10 | 80.43 | — | 1.00 (0.99–1.00) | 3.9% | 0 / 0 / 173 |
| FP16 | 69.10 | 80.43 | -0.01 | 0.59 (0.59–0.59) | 1.8% | 0 / 139 / 1 |
| INT8 entropy, full | 64.90 | 77.27 | -4.21 | 0.81 (0.81–0.81) | 39.2% | 135 / 80 / 1 |
| INT8 max, full | 30.41 | 43.78 | -38.70 | 0.81 (0.81–0.81) | 38.3% | 135 / 80 / 1 |
| INT8, head FP16 | 64.69 | 77.14 | -4.41 | 0.81 (0.81–0.81) | 38.7% | 124 / 93 / 1 |
| INT8, squeeze-excite FP16 | 66.27 | 78.26 | -2.83 | 0.75 (0.75–0.75) | 32.9% | 73 / 147 / 1 |
| INT8, SE + head FP16 | 66.00 | 78.04 | -3.10 | 0.75 (0.75–0.75) | 31.9% | 68 / 154 / 1 |
| INT8, QAT weights, re-quantized (same Q/DQ placement as the rows above) | 66.26 | 78.48 | -2.85 | 0.81 (0.81–0.81) | 38.9% | 135 / 80 / 1 |
| INT8, QAT weights, re-quantized, squeeze-excite FP16 | 67.04 | 78.98 | -2.07 | 0.75 (0.75–0.75) | 33.2% | 73 / 147 / 1 |
| INT8, QAT graph as trained (Q/DQ at conv inputs, rest FP32) | 68.43 | 79.96 | -0.68 | 1.33 (1.33–1.33) | 30.1% | 89 / 0 / 117 |
| INT8, QAT graph as trained, squeeze-excite unquantized | 68.46 | 79.92 | -0.64 | 1.42 (1.42–1.42) | 32.5% | 74 / 0 / 150 |

QAT = 3 epochs of self-distillation from the FP32 model on VOC JPEGs outside the validation set (no labels used); validation mIoU was only used for reporting. ORT TensorRT EP on the INT8 entropy file: mIoU 0.04 with ORT defaults, 64.99 with ORT graph optimization disabled (S1 p50 1.41 (0.98–1.43) ms); see Known issues.
<!-- END:table7 -->

## Qualcomm AI Hub Models (qai_hub_models 0.68.0)

The same profiling applied to Qualcomm's own published recipes. Every variant is checked
against the stock model before upload; the scripts and raw results with every job ID are
linked under each table.

### Table 8 — video classifiers, every `Conv3d` run as a `Conv2d`
<!-- BEGIN:table8 -->
| Model | Precision | Runtime | Device | Stock | Conv3d as Conv2d | Change |
|---|---|---|---|---|---|---|
| ResNet-(2+1)D | float | TFLite | Galaxy S25 | 249.19 (245.13–249.87) | 11.56 (11.45–11.66) | 22× faster |
| ResNet-(2+1)D | float | TFLite | Galaxy S24 | 235.28 (234.08–247.98) | 15.32 (15.27–15.59) | 15× faster |
| ResNet-(2+1)D | float | TFLite | Galaxy S23 | 338.38 (335.67–339.86) | 20.79 (20.33–20.87) | 16× faster |
| ResNet-(2+1)D | w8a8 | TFLite | Galaxy S25 | 496.83 (492.62–497.32) | 2.75 (2.75–2.76) | 180× faster |
| ResNet-(2+1)D | w8a8 | TFLite | Galaxy S24 | 570.72 (570.20–582.29) | 3.33 (3.32–3.35) | 172× faster |
| ResNet-(2+1)D | w8a8 | TFLite | Galaxy S23 | 777.15 (776.05–777.77) | 4.83 (4.82–4.84) | 161× faster |
| ResNet-(2+1)D | float | QNN DLC | Galaxy S25 | 7.08 (7.08–7.09) | 11.82 (11.64–11.84) | 1.67× slower |
| ResNet-(2+1)D | w8a8 | QNN DLC | Galaxy S25 | 2.20 (2.19–2.23) | 6.02 (6.01–6.05) | 2.74× slower |
| ResNet-(2+1)D | float | ONNX | Galaxy S25 | 7.02 (7.01–7.03) | 11.58 (11.41–11.60) | 1.65× slower |
| ResNet-(2+1)D | w8a8 | ONNX | Galaxy S25 | 2.15 (2.14–2.19) | 3.30 (3.30–3.33) | 1.54× slower |
| ResNet-Mixed | float | TFLite | Galaxy S25 | 177.70 (172.21–177.71) | 8.42 (8.41–8.43) | 21× faster |
| ResNet-Mixed | float | TFLite | Galaxy S24 | 201.79 (200.04–203.91) | 9.82 (9.82–9.82) | 21× faster |
| ResNet-Mixed | float | TFLite | Galaxy S23 | 247.05 (246.74–256.94) | 13.19 (13.15–13.26) | 19× faster |
| ResNet-Mixed | w8a8 | TFLite | Galaxy S25 | 327.93 (327.87–328.65) | 2.19 (2.19–2.19) | 150× faster |
| ResNet-Mixed | w8a8 | TFLite | Galaxy S24 | 418.58 (417.02–418.85) | 2.71 (2.71–2.71) | 154× faster |
| ResNet-Mixed | w8a8 | TFLite | Galaxy S23 | 555.14 (554.91–556.04) | 3.96 (3.95–4.03) | 140× faster |
| ResNet-Mixed | float | QNN DLC | Galaxy S25 | 7.47 (7.47–7.48) | 7.67 (7.66–7.68) | 2.6% slower |
| ResNet-Mixed | w8a8 | QNN DLC | Galaxy S25 | 2.18 (2.18–2.19) | 3.51 (3.49–3.51) | 1.61× slower |
| ResNet-Mixed | float | ONNX | Galaxy S25 | 7.68 (7.68–7.68) | 7.52 (7.52–7.53) | 2.1% faster |
| ResNet-Mixed | w8a8 | ONNX | Galaxy S25 | 2.24 (2.23–2.24) | 2.53 (2.52–2.55) | 12.9% slower |
| ResNet-3D | float | TFLite | Galaxy S25 | 163.74 (162.51–164.85) | 10.75 (10.75–10.75) | 15× faster |
| ResNet-3D | float | TFLite | Galaxy S24 | 170.82 (162.25–171.10) | 13.90 (13.60–14.05) | 12× faster |
| ResNet-3D | float | TFLite | Galaxy S23 | 230.10 (227.53–231.73) | 19.34 (19.18–19.48) | 12× faster |
| ResNet-3D | w8a8 | TFLite | Galaxy S25 | 134.83 (134.17–135.63) | 2.78 (2.77–2.79) | 48× faster |
| ResNet-3D | w8a8 | TFLite | Galaxy S24 | 189.13 (188.89–191.18) | 3.34 (3.33–3.34) | 57× faster |
| ResNet-3D | w8a8 | TFLite | Galaxy S23 | 238.62 (234.30–243.83) | 4.61 (4.61–4.63) | 52× faster |
| ResNet-3D | float | QNN DLC | Galaxy S25 | 7.61 (7.61–7.61) | 10.48 (10.47–10.49) | 37.8% slower |
| ResNet-3D | w8a8 | QNN DLC | Galaxy S25 | 2.34 (2.34–2.34) | 4.87 (4.86–4.88) | 2.08× slower |
| ResNet-3D | float | ONNX | Galaxy S25 | 7.66 (7.64–7.69) | 10.00 (9.95–10.13) | 30.6% slower |
| ResNet-3D | w8a8 | ONNX | Galaxy S25 | 2.31 (2.30–2.31) | 3.22 (3.21–3.23) | 39.7% slower |

Each model exported with its own qai_hub_models 0.68.0 recipe; the rewritten variant wraps the network in `VideoResNetAs2d` ([`conv3d_as_conv2d.py`](edgebench/hub/conv3d_as_conv2d.py)), same weights. On-device outputs of stock vs rewritten (float TFLite, 3 clips of the bundled video; [`qc_video_ondevice.json`](results/raw/qc_video_ondevice.json)): Galaxy S25: same top-1 on every clip, same top-5, largest probability difference 0.0015; Galaxy S24: same top-1 on every clip, same top-5 except rank 5 of one ResNet-3D clip, where the float32 reference has ranks 5 and 6 5e-06 apart, largest probability difference 0.0029. AI Hub statistic: minimum over the on-device runs of one profile job; median of 3 jobs (min–max), ms. Job IDs are in the linked JSON. [`qc_video_matrix.json`](results/raw/qc_video_matrix.json)

Kinetics-400 accuracy, top-1 / top-5 % on 100 videos of validation part 0 (500 views), w8a8 TFLite on Galaxy S25, from qai_hub_models' own `qai-hub-models evaluate --hub-model-id` on the compiled models ([`qc_video_accuracy.json`](results/raw/qc_video_accuracy.json)):

| Model | w8a8 calibration | fp32 PyTorch | Stock | Conv3d as Conv2d |
|---|---|---|---|---|
| ResNet-(2+1)D | Kinetics-400, 100 views | 66.0 / 83.0 | 65.0 / 84.0 | 65.0 / 82.0 |
| ResNet-(2+1)D | bundled video, 8 clips | 66.0 / 83.0 | 51.0 / 83.0 | 51.0 / 83.0 |
| ResNet-Mixed | Kinetics-400, 100 views | 59.0 / 84.0 | 58.0 / 85.0 | 59.0 / 84.0 |
| ResNet-Mixed | bundled video, 8 clips | 59.0 / 84.0 | 56.0 / 87.0 | 56.0 / 86.0 |
| ResNet-3D | Kinetics-400, 100 views | 61.0 / 86.0 | 60.0 / 85.0 | 59.0 / 84.0 |
| ResNet-3D | bundled video, 8 clips | 61.0 / 86.0 | 59.0 / 86.0 | 60.0 / 86.0 |

The 8-clip models are the w8a8 rows of the table above. The Kinetics-400 calibration uses one view from each of 100 videos that are not among the evaluated ones ([`qc_video_kinetics_quant.py`](edgebench/hub/qc_video_kinetics_quant.py), [`qc_video_kinetics_quant.json`](results/raw/qc_video_kinetics_quant.json)).
<!-- END:table8 -->

The rewrite keeps activations as `(T, C, H, W)`, so a `Conv3d` becomes one `Conv2d` over
neighbouring frames stacked on channels. Equivalence: float64 unit tests against `nn.Conv3d`
([`tests/test_conv3d_as_conv2d.py`](tests/test_conv3d_as_conv2d.py)), and the models' own
`test.py` pass unchanged on the rewritten networks
([`scripts/qaihm_video_tests.sh`](scripts/qaihm_video_tests.sh)).

### Table 9 — one rank-5 op vs the same data as rank 4
<!-- BEGIN:table9 -->
| Op | Layout | Device | Runtime | Op layer (ran on) | Whole model |
|---|---|---|---|---|---|
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S25 | TFLite | 99.035 (96.539–100.552) (NPU) | 85.749 (84.546–86.863) |
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S25 | TFLite, `--compute_unit cpu` | 0.414 (0.372–0.435) (CPU) | 0.364 (0.361–0.430) |
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S25 | QNN DLC | — | 91.293 (89.005–91.446) |
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S24 | TFLite | 97.328 (96.329–98.046) (NPU) | 93.046 (91.768–93.824) |
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S24 | QNN DLC | — | 93.475 (93.033–94.453) |
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S23 | TFLite | 129.189 (129.035–130.100) (NPU) | 131.978 (131.809–132.355) |
| PAD | 5-D (1, 64, 16, 56, 56) | Galaxy S23 | QNN DLC | — | 131.412 (130.107–132.532) |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S25 | TFLite | 0.189 (0.187–0.189) (GPU) | 2.494 (2.490–2.547) |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S25 | TFLite, `--compute_unit npu` | 0.434 (0.345–0.474) (CPU) | 0.356 (0.353–0.422) |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S25 | QNN DLC | — | failed: `QNN_COMMON_ERROR_MEM_ALLOC` |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S24 | TFLite | 0.248 (0.248–0.271) (GPU) | 3.034 (2.933–3.107) |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S24 | QNN DLC | — | failed: `QNN_COMMON_ERROR_MEM_ALLOC` |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S23 | TFLite | 0.286 (0.281–0.288) (GPU) | 3.593 (3.480–3.678) |
| PAD | 4-D, D in N (16, 64, 56, 56) | Galaxy S23 | QNN DLC | — | failed: `QNN_COMMON_ERROR_MEM_ALLOC` |
| PAD | 4-D, D in C (1, 1024, 56, 56) | Galaxy S25 | TFLite | 0.291 (0.281–0.294) (GPU) | 2.726 (2.707–2.732) |
| PAD | 4-D, D in C (1, 1024, 56, 56) | Galaxy S25 | TFLite, `--compute_unit npu` | 0.224 (0.193–0.227) (CPU) | 0.210 (0.200–0.291) |
| PAD | 4-D, D in C (1, 1024, 56, 56) | Galaxy S25 | QNN DLC | — | failed: `QNN_COMMON_ERROR_MEM_ALLOC` |
| ADD | 5-D (1, 64, 16, 56, 56) | Galaxy S25 | TFLite | 2.005 (1.998–2.009) (NPU) | 2.151 (2.143–2.175) |
| ADD | 5-D (1, 64, 16, 56, 56) | Galaxy S25 | QNN DLC | — | 2.164 (2.142–2.170) |
| ADD | 5-D (1, 64, 16, 56, 56) | Galaxy S24 | TFLite | 1.828 (1.824–1.872) (NPU) | 2.340 (2.271–2.402) |
| ADD | 5-D (1, 64, 16, 56, 56) | Galaxy S24 | QNN DLC | — | 2.413 (2.376–2.433) |
| ADD | 5-D (1, 64, 16, 56, 56) | Galaxy S23 | TFLite | 2.587 (2.586–2.591) (NPU) | 2.851 (2.833–3.046) |
| ADD | 5-D (1, 64, 16, 56, 56) | Galaxy S23 | QNN DLC | — | 2.996 (2.945–3.028) |
| ADD | 4-D, D in N (16, 64, 56, 56) | Galaxy S25 | TFLite | 1.441 (1.441–1.448) (NPU) | 2.094 (2.089–2.182) |
| ADD | 4-D, D in N (16, 64, 56, 56) | Galaxy S25 | QNN DLC | — | 2.097 (2.093–2.110) |
| ADD | 4-D, D in N (16, 64, 56, 56) | Galaxy S24 | TFLite | 1.444 (1.443–1.448) (NPU) | 2.198 (2.193–2.231) |
| ADD | 4-D, D in N (16, 64, 56, 56) | Galaxy S24 | QNN DLC | — | 2.298 (2.212–2.332) |
| ADD | 4-D, D in N (16, 64, 56, 56) | Galaxy S23 | TFLite | 2.168 (2.167–2.170) (NPU) | 2.801 (2.772–3.022) |
| ADD | 4-D, D in N (16, 64, 56, 56) | Galaxy S23 | QNN DLC | — | 2.670 (2.600–2.855) |

Same number of elements in every layout. Channel-last input and output, so the compiled graph is the op alone ([`qc_rank5_ops.py`](edgebench/hub/qc_rank5_ops.py)). QNN DLC profiles give no per-op time here, so only the whole model is shown. AI Hub statistic: minimum over the on-device runs of one profile job; median of 3 jobs (min–max), ms. Job IDs are in the linked JSON. [`qc_rank5_ops.json`](results/raw/qc_rank5_ops.json)
<!-- END:table9 -->

### Table 10 — YOLOX, Focus stem run as a conv
<!-- BEGIN:table10 -->
| Model | Precision | Device | Stock Focus | Focus as conv | Change |
|---|---|---|---|---|---|
| yolox_s | float | Galaxy S25 | 3.78 (3.78–3.80) | 3.45 (3.44–3.45) | 8.9% faster |
| yolox_s | float | Galaxy S24 | 4.92 (4.90–4.92) | 4.44 (4.43–4.45) | 9.7% faster |
| yolox_s | float | Galaxy S23 | 6.11 (6.10–6.11) | 6.01 (6.01–6.02) | 1.5% faster |
| yolox_s | w8a8 | Galaxy S25 | 1.15 (1.15–1.15) | 1.11 (1.11–1.11) | 3.0% faster |
| yolox_s | w8a8 | Galaxy S24 | 1.58 (1.58–1.58) | 1.54 (1.53–1.55) | 2.3% faster |
| yolox_s | w8a8 | Galaxy S23 | 2.35 (2.34–2.35) | 2.30 (2.29–2.30) | 2.1% faster |
| yolox_m | float | Galaxy S25 | 7.51 (7.51–7.53) | 7.33 (7.32–7.35) | 2.4% faster |
| yolox_m | float | Galaxy S24 | 9.81 (9.79–9.81) | 9.50 (9.48–9.50) | 3.2% faster |
| yolox_m | float | Galaxy S23 | 13.09 (13.08–13.17) | 12.61 (12.57–12.66) | 3.7% faster |
| yolox_m | w8a8 | Galaxy S25 | 2.28 (2.26–2.28) | 2.25 (2.24–2.25) | 1.6% faster |
| yolox_m | w8a8 | Galaxy S24 | 2.96 (2.95–2.96) | 2.92 (2.91–2.92) | 1.4% faster |
| yolox_m | w8a8 | Galaxy S23 | 4.23 (4.23–4.28) | 4.17 (4.17–4.18) | 1.4% faster |

TFLite, channel-last input, as in `Model.get_hub_compile_options`. AI Hub statistic: minimum over the on-device runs of one profile job; median of 3 jobs (min–max), ms. Job IDs are in the linked JSON. [`qc_focus_matrix.json`](results/raw/qc_focus_matrix.json); reported as [qualcomm/ai-hub-models#386](https://github.com/qualcomm/ai-hub-models/issues/386).
<!-- END:table10 -->

### Table 11 — MobileSAM image encoder, TinyViT windows in rank 4
<!-- BEGIN:table11 -->
| Device | Runtime | Published (perf.yaml) | Stock | Windows in rank 4 | `Conv2DInplaceLinear` on the MLP | MLP on the map | MLP on the map vs stock |
|---|---|---|---|---|---|---|---|
| Galaxy S25 (Family) | TFLite | 428.939 | 544.62 (541.61–545.25) | 543.88 (536.35–549.57) | 88.21 (87.89–88.21) | 41.40 (41.22–41.57) | 13× faster |
| Galaxy S25 (Family) | QNN DLC | 48.886 | 48.29 (47.82–49.34) | 47.70 (46.82–47.92) | 140.62 (140.61–141.42) | 41.49 (41.40–42.23) | 14.1% faster |
| Galaxy S25 (Family) | ONNX | 380.233 | 381.60 (377.48–383.46) | — | — | 118.60 (117.71–119.37) | 3.2× faster |
| Galaxy S25 | TFLite | 428.939 | 544.75 (540.98–546.44) | — | — | 41.60 (41.19–41.61) | 13× faster |
| Galaxy S24 | TFLite | 490.256 | 601.03 (588.88–601.85) | — | — | 55.76 (55.42–55.95) | 11× faster |
| Galaxy S24 | QNN DLC | 79.943 | 58.64 (58.47–58.69) | — | — | 56.65 (56.07–56.77) | 3.4% faster |
| Galaxy S23 | TFLite | — | 766.32 (765.46–772.65) | — | — | 78.42 (77.81–78.64) | 9.8× faster |
| Galaxy S23 | QNN DLC | — | 89.89 (89.56–89.95) | — | — | 79.09 (78.74–79.41) | 12.0% faster |
| Galaxy S22 | TFLite | 195.122 | 260.53 (260.01–260.99) | — | — | 236.45 (235.51–236.78) | 9.2% faster |
| Galaxy S22 | QNN DLC | 301.859 | 302.49 (302.43–303.71) | — | — | 206.25 (205.92–207.23) | 31.8% faster |

Float, 1024×1024 input, qai_hub_models 0.68.0 recipe. `Conv2DInplaceLinear` is the package's own Linear-to-1x1-Conv2d patch, which it applies to the MobileSAM decoder, here applied to the TinyViT MLPs (PyTorch output within 6e-07 of stock). The other variants apply [`patch_tinyvit`](edgebench/hub/tinyvit_rank4.py); PyTorch output differs from stock by at most 0.0. On-device, bundled image, stock vs MLP on the map: QNN DLC on Galaxy S25 (Family): largest difference between the image embeddings 0, cosine similarity to float32 PyTorch 0.99974 (stock) and 0.99974 (MLP on the map); TFLite on Galaxy S25 (Family): largest difference between the image embeddings 0, cosine similarity to float32 PyTorch 0.99975 (stock) and 0.99975 (MLP on the map). AI Hub statistic: minimum over the on-device runs of one profile job; median of 3 jobs (min–max), ms. Job IDs are in the linked JSON. [`qc_mobilesam.json`](results/raw/qc_mobilesam.json)
<!-- END:table11 -->

## Qualcomm AI Hub jobs

Every profile job is public-linkable (sign-in required to view); compile, quantize and
inference job IDs are in [`results/raw/hub_jobs.csv`](results/raw/hub_jobs.csv).

<!-- BEGIN:hubjobs -->
| Model | Precision | Device | Profile jobs |
|---|---|---|---|
| yolox_s | float | S25 | [jgkjql7wp](https://workbench.aihub.qualcomm.com/jobs/jgkjql7wp/) · [j5qjr7eng](https://workbench.aihub.qualcomm.com/jobs/j5qjr7eng/) · [jglj206j5](https://workbench.aihub.qualcomm.com/jobs/jglj206j5/) |
| yolox_s | float | S22 | [j56kz3e6g](https://workbench.aihub.qualcomm.com/jobs/j56kz3e6g/) · [jp3y14v3g](https://workbench.aihub.qualcomm.com/jobs/jp3y14v3g/) · [jgojn1kq5](https://workbench.aihub.qualcomm.com/jobs/jgojn1kq5/) |
| yolox_s | w8a8 | S25 | [jpvjr1rkp](https://workbench.aihub.qualcomm.com/jobs/jpvjr1rkp/) · [jgjj202vg](https://workbench.aihub.qualcomm.com/jobs/jgjj202vg/) · [jpejwrwo5](https://workbench.aihub.qualcomm.com/jobs/jpejwrwo5/) |
| yolox_s | w8a8 | S22 | [jgz1jxjop](https://workbench.aihub.qualcomm.com/jobs/jgz1jxjop/) · [j5wj3d33g](https://workbench.aihub.qualcomm.com/jobs/j5wj3d33g/) · [jg96y3ywg](https://workbench.aihub.qualcomm.com/jobs/jg96y3ywg/) |
| yolox_s_focusconv | float | S25 | [jp0n211n5](https://workbench.aihub.qualcomm.com/jobs/jp0n211n5/) · [jp8lm33og](https://workbench.aihub.qualcomm.com/jobs/jp8lm33og/) · [jgkjqllnp](https://workbench.aihub.qualcomm.com/jobs/jgkjqllnp/) |
| yolox_s_focusconv | float | S22 | [j5qjr77og](https://workbench.aihub.qualcomm.com/jobs/j5qjr77og/) · [jglj20em5](https://workbench.aihub.qualcomm.com/jobs/jglj20em5/) · [j56kz3qyg](https://workbench.aihub.qualcomm.com/jobs/j56kz3qyg/) |
| yolox_s_focusconv | w8a8 | S25 | [jp3y14qng](https://workbench.aihub.qualcomm.com/jobs/jp3y14qng/) · [jgojn1ek5](https://workbench.aihub.qualcomm.com/jobs/jgojn1ek5/) · [jpvjr1zrp](https://workbench.aihub.qualcomm.com/jobs/jpvjr1zrp/) |
| yolox_s_focusconv | w8a8 | S22 | [jgjj20keg](https://workbench.aihub.qualcomm.com/jobs/jgjj20keg/) · [jpejwr4v5](https://workbench.aihub.qualcomm.com/jobs/jpejwr4v5/) · [jgz1jxvxp](https://workbench.aihub.qualcomm.com/jobs/jgz1jxvxp/) |
| lraspp_mnv3 | float | S25 | [jglj202j5](https://workbench.aihub.qualcomm.com/jobs/jglj202j5/) · [j56kz3z6g](https://workbench.aihub.qualcomm.com/jobs/j56kz3z6g/) · [jp3y1413g](https://workbench.aihub.qualcomm.com/jobs/jp3y1413g/) |
| lraspp_mnv3 | float | S22 | [jpvjr1vkp](https://workbench.aihub.qualcomm.com/jobs/jpvjr1vkp/) · [jgjj20evg](https://workbench.aihub.qualcomm.com/jobs/jgjj20evg/) · [jpejwrko5](https://workbench.aihub.qualcomm.com/jobs/jpejwrko5/) |
| lraspp_mnv3 | w8a8 | S25 | [jgz1jxrop](https://workbench.aihub.qualcomm.com/jobs/jgz1jxrop/) · [j5wj3dq3g](https://workbench.aihub.qualcomm.com/jobs/j5wj3dq3g/) · [jg96y3wwg](https://workbench.aihub.qualcomm.com/jobs/jg96y3wwg/) |
| lraspp_mnv3 | w8a8 | S22 | [jp1rwde85](https://workbench.aihub.qualcomm.com/jobs/jp1rwde85/) · [jgdjqrorg](https://workbench.aihub.qualcomm.com/jobs/jgdjqrorg/) · [j57qljxvp](https://workbench.aihub.qualcomm.com/jobs/j57qljxvp/) |
<!-- END:hubjobs -->

## Known issues (reported, not hidden)

- **ONNX Runtime TensorRT EP + quantized LRASPP gives wrong output with ORT defaults** (mIoU
  0.0, Table 5). Root cause, from `scripts/debug_ort_trt_seg.py` and `debug_ort_trt_seg2.py`
  (evidence in `results/env/ort_trt_lraspp_debug.json`): the ONNX file has no bias Q/DQ nodes,
  but ORT's own graph optimizer (level "basic" and above) inserts 46 int32
  `<conv>_bias_dq` DequantizeLinear nodes before the TensorRT EP sees the graph. TensorRT's
  parser rejects them ("only activation datatypes allowed as input to this layer"), they fall
  back to the CPU EP, and the model is cut into 47 TensorRT subgraphs with 138 host copies whose
  combined output is NaN. With CPU fallback disabled the session refuses to start, which is
  how the harness caught it. Workaround: `graph_optimization_level = ORT_DISABLE_ALL`
  (`EDGEBENCH_ORT_DISABLE_OPT=1` in this harness). The whole graph then runs on TensorRT and
  scores mIoU 64.99 on the full validation set, against 64.90 for native TensorRT (footnote of
  Table 7). The 0.0 stays in Table 5 because it is what the default configuration produces.
- **ONNX Runtime CUDA EP and CPU EP are slower in INT8 than in FP32.** Neither has fused
  integer kernels for these graphs, so Q/DQ pairs are executed as extra work. This is expected
  behaviour for Q/DQ models outside TensorRT, and is why the INT8 columns for those providers
  are not a recommendation.
- **Plain-enqueue Python timings are noisy at batch 1** (sub-millisecond engines, host wake-up
  jitter). Their spread is printed; the CUDA-graph rows are the stable ones.
- GPU clocks were not locked; drift is logged per run and filtered (see METHOD).
- **TensorRT 11 engine files are larger for some precisions** (FP32 YOLOX-s: 126 MB vs 42 MB on
  TensorRT 10, and FP16 LRASPP 78 MB vs 8 MB, from the same ONNX files; artifact columns of
  Tables 1 and 5). The build log reports 130 MB of weights memory for a
  36 MB model, so the builder chose tactics that store expanded weights; `--noTF32` on the
  same file gives a 44 MB engine. Latency is in Tables 1 and 5; accuracy was not re-measured
  on TensorRT 11 engines.

## Layout

```
edgebench/export   PyTorch -> ONNX, gate G1, Focus->conv variant
edgebench/quant    ORT static quantizer (ModelOpt is driven from scripts/)
edgebench/runners  TensorRT (plain + CUDA graph), ONNX Runtime, PyTorch
edgebench/bench    latency protocol, trtexec sweep, end-to-end scope, GPU state logging
edgebench/eval     COCO mAP, VOC mIoU, paired bootstrap
edgebench/hub      Qualcomm AI Hub compile / profile / on-device accuracy; qai_hub_models
                   rewrites (conv3d_as_conv2d, tinyvit_rank4) and the jobs that measure them
edgebench/report   results.csv -> tables, plots, layer analysis, README injection
results/           results.csv, tables.md, plots, raw rows, per-iteration times, layer profiles
docs/              METHOD.md, WRITEUP.md
```

## Requirements

Windows 11 + WSL2 (or Linux), an NVIDIA GPU with a current driver, Docker with GPU support,
about 60 GB of disk. Phone results need a free [Qualcomm AI Hub](https://aihub.qualcomm.com)
account; run `qai-hub configure` yourself — the token lives in `~/.qai_hub/` and is never
written to this repository.

## License

Apache-2.0. YOLOX is Apache-2.0 (Megvii); torchvision models are BSD-3-Clause. COCO and Pascal
VOC images are downloaded by `make data` and are not redistributed here.
