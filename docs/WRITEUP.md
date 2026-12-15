# Why INT8 underdelivers at batch 1

*Every number below is measured on this repository's RTX 4070 runs and comes from
`results/results.csv` / `results/layer_analysis.json`; the tables are generated, not typed.*

## The observation

INT8 is usually sold as "2–4× faster than FP32, about 2× faster than FP16". On YOLOX-s at
batch 1, the strongly typed TensorRT INT8 engine is only **1.29× faster than FP16**
(0.73 ms vs 0.94 ms). On LRASPP-MobileNetV3 it is **slower** than FP16 (0.81 ms vs 0.59 ms)
and loses 4.2 mIoU. The same INT8 YOLOX engine at batch 32 is 1.61× faster than FP16.

<!-- BEGIN:table2 -->
| Batch | FP16 img/s | INT8 img/s | INT8/FP16 speedup | FP16 p50 ms | INT8 p50 ms |
|---|---|---|---|---|---|
| 1 | 1066 | 1378 | 1.29× | 0.94 (0.94–0.94) | 0.73 (0.73–0.73) |
| 8 | 1643 | 2519 | 1.53× | 4.87 (4.87–4.87)* | 3.18 (3.18–3.18) |
| 32 | 1604 | 2576 | 1.61× | 19.95 (19.93–19.98)* | 12.42 (12.39–12.43) |
<!-- END:table2 -->

## Three causes, in order of size

**1. At batch 1 the GPU is not the bottleneck; fixed per-layer cost is.** A 640×640 YOLOX-s
forward pass is ~150 small kernels. Under TensorRT's per-layer profiler the convolution layers
take 1.52 ms in the FP16 engine and 1.47 ms in the INT8 engine at batch 1: almost no gain. At
batch 32 the same layers take 14.6 ms in FP16 and 8.0 ms in INT8, a 1.8× gain. INT8 halves the
arithmetic and the memory traffic per activation, but at batch 1 each kernel is so short that
launch, scheduling and cache-cold overhead dominate, and those do not shrink with bit width.
The INT8/FP16 ratio climbing 1.29× → 1.53× → 1.61× with batch size is this effect.

**2. Precision boundaries cost real time.** An INT8 engine is never all INT8. Here 117 layers
run in INT8 and 32 stay in FP16 (the Focus slices, the final prediction convolutions, the output
decode). Every crossing needs a Reformat layer. Reformat layers
take 20% of profiled time in the FP16 engine and **30%** in the INT8 engine at batch 1 (9% vs
19% at batch 32). In the MobileNetV3 model it is worse: hard-swish and squeeze-excite blocks
force 107 Reformat layers against 43 in FP16, 39% of profiled time, which is why that INT8
engine loses to FP16 outright. Keeping the squeeze-excite blocks in FP16 removes boundaries and
makes the mixed engine both faster (0.75 ms) and more accurate (−2.8 instead of −4.2 mIoU):
fewer INT8 layers, better result.

**3. The model is a shrinking share of the request.** End to end (JPEG decode, letterbox,
copies, engine, NMS) one image takes 4.51 ms with FP16 and 4.24 ms with INT8. The 0.21 ms the
engine saves is a 6% improvement for the caller. And an application that calls
`execute_async_v3` in a plain loop, without CUDA graphs and spin-wait, sees host launch
overhead larger than the difference between the two engines.

<!-- BEGIN:table6 -->
| Precision | S1 compute (trtexec) | S1 compute (python, CUDA graph) | S1 (python, plain enqueue) | S2 = S1 + H2D/D2H (plain enqueue) | S3 end-to-end (CPU decode + NMS) | S3 stages: decode / preprocess / infer+copies / NMS | S3-gpu (nvJPEG decode, GPU letterbox + NMS) | S3-gpu stages | S3-hybrid (CPU decode, GPU letterbox + NMS) |
|---|---|---|---|---|---|---|---|---|---|
| FP32 | 2.27 (2.27–2.27) | 2.27 (2.27–2.28) | 2.60 (2.57–2.63) | 3.18 (3.12–3.65) | 5.60 (5.59–5.63) | 1.25 / 0.48 / 2.89 / 0.84 | 4.81 (4.68–4.89) | 1.24 / 0.13 / 2.27 / 1.29 | 4.96 (4.72–4.98) |
| FP16 | 0.94 (0.94–0.94) | 0.94 (0.94–0.94) | 1.33 (1.33–1.85) | 2.36 (2.35–2.37) | 4.51 (4.43–4.55) | 1.28 / 0.51 / 1.74 / 0.90 | 3.45 (3.25–3.48) | 1.22 / 0.12 / 1.04 / 0.94 | 3.55 (3.52–3.59)* |
| INT8 entropy | 0.73 (0.73–0.73) | 0.73 (0.73–0.73) | 1.78 (1.76–2.99) | 2.28 (2.26–2.31) | 4.24 (4.00–4.29) | 1.26 / 0.51 / 1.49 / 0.90 | 3.31 (3.26–3.39) | 1.24 / 0.12 / 0.89 / 0.93 | 3.17 (3.16–3.29) |
| INT8 head FP16 | 0.81 (0.81–0.81) | 0.81 (0.81–0.81) | 1.98 (1.93–2.00) | 2.52 (2.51–2.53) | 4.21 (4.12–4.39) | 1.25 / 0.47 / 1.58 / 0.82 | 3.45 (3.24–3.59) | 1.28 / 0.14 / 0.99 / 1.27 | 3.34 (3.27–3.67) |

All ms, batch 1, median of 3 per-process p50s (min–max). S3 = JPEG decode (from RAM) + letterbox + H2D + engine + D2H + decode/NMS at conf 0.25, single host thread, 1,000 COCO images per process. S3-gpu keeps the image on the GPU from nvJPEG decode to NMS (only the JPEG bytes go up and the kept boxes come back); S3-hybrid decodes on the CPU with OpenCV and does the rest on the GPU.
<!-- END:table6 -->

## What INT8 costs

<!-- BEGIN:table3 -->
| Variant | AP | ΔAP vs FP32 (95% CI) | p50 ms | # Reformat layers | Reformat share of time | INT8 / FP16 / FP32 layers |
|---|---|---|---|---|---|---|
| FP32 (reference) | 40.48 | — | 2.27 (2.27–2.27) | 98 | 8.8% | 0 / 0 / 260 |
| FP16 | 40.47 | -0.01 (-0.04, +0.01) | 0.94 (0.94–0.94) | 56 | 20.5% | 0 / 164 / 1 |
| INT8 entropy, full | 39.77 | -0.71 (-0.91, -0.53) | 0.73 (0.73–0.73) | 44 | 30.2% | 117 / 32 / 1 |
| INT8 max, full | 38.63 | -1.85 (-2.10, -1.67) | 0.73 (0.73–0.73) | 43 | 29.7% | 117 / 32 / 1 |
| INT8 entropy, head FP16 | 40.18 | -0.30 (-0.49, -0.17) | 0.81 (0.81–0.81) | 68 | 28.9% | 99 / 85 / 1 |
<!-- END:table3 -->

Entropy calibration loses 0.71 AP (95% CI −0.91 to −0.53); max calibration loses 1.85 AP at the
same speed, so the calibrator choice is free accuracy. Keeping the detection head in FP16
recovers most of the loss (−0.30 AP) for 0.08 ms. Gate G2 (INT8 may lose at most 3 mAP) passes
for every variant.

## Where INT8 does deliver

- **Throughput serving.** At batch 32 INT8 gives 1.61× the images per second of FP16.
- **NPUs.** On the Snapdragon 8 Elite NPU the 8-bit model is 3.1× faster than the float model
  (0.98 ms vs 3.09 ms), and 5.2× on the older Snapdragon 8 Gen 1. Integer accelerators have no
  fast float path to fall back on, so the boundary problem disappears: every layer ran on the
  NPU in every profile.
- **Not on this desktop CPU.** ONNX Runtime's QDQ INT8 model is slower than FP32 on the CPU EP
  (87 ms vs 52 ms): the SiLU activations stay in float, so every conv is wrapped in
  dequantize/quantize pairs.

## Conclusion

For a single-stream, batch-1 GPU deployment of a small detector, **FP16 is the default**: it is
free (−0.01 AP) and already 2.4× faster than FP32. INT8 buys another 1.29× in engine time, about
6% end to end, for −0.7 AP. INT8 earns its complexity when the workload is batched, when the
target is an integer NPU, or when engine size matters (10 MB vs 20 MB). Measure the precision
boundaries before assuming the speedup: the layer profile predicted every result above.

---

## Appendix: interview prep

**"Walk me through the project."** Two models, YOLOX-s and a MobileNetV3 segmentation model,
taken from PyTorch to ONNX to FP32/FP16/INT8, measured on TensorRT, three ONNX Runtime
providers and two Snapdragon phones through Qualcomm AI Hub. One command reproduces it; every
table is generated from one CSV.

**"How do you know your latency numbers are right?"** Three independent checks. The Python
harness with CUDA graphs reproduces trtexec within about 1%. ONNX Runtime sessions run with CPU
fallback disabled, so a GPU number cannot secretly be a CPU number. And each number is the
median of three fresh processes with the spread printed next to it; runs with GPU clock drift
over 5% or spread over 10% are discarded and logged.

**"Why explicit Q/DQ instead of TensorRT's calibrator?"** Implicit quantization is deprecated
in TensorRT 10 and lets the builder choose precision per layer for speed, so you cannot say
what you measured. With Q/DQ nodes plus `--stronglyTyped` the ONNX file fully determines every
tensor's type, the same file runs on ONNX Runtime, and ablations (head in FP16) are a one-line
node exclusion.

**"Why is INT8 only 1.3× faster than FP16?"** The three causes above: batch 1 is
overhead-bound (conv time nearly identical in the profiler, 1.8× better at batch 32); precision
boundaries add Reformat layers (30% of INT8 time vs 20% of FP16); and the engine is under half
of end-to-end time.

**"What surprised you?"** Two things. First, the stock YOLOX export was far slower on the phone
than expected even with every layer on the NPU. The per-layer profile showed the four strided
slices of the Focus stem dominating. Replacing Focus with a mathematically identical 2×2
stride-2 convolution (max output difference 0.0) cut Galaxy S25 float latency from 9.3 ms to
3.1 ms and 8-bit from 5.5 ms to 0.98 ms. I then checked the finding against Qualcomm's own
recipe before reporting it: their compile options force channel-last input, which already
removes most of the cost, so on their pipeline the conv stem is worth 9 to 10% for float
YOLOX-s on two phones and 1 to 4% elsewhere (72 jobs, faster in all 12 cells). The big number
was specific to my export; the small one is what I reported upstream. Second, on MobileNetV3,
quantizing *fewer* layers made the engine faster.

**"What is TF32 and did it affect your FP32 numbers?"** On Ampere and later, TensorRT may run
FP32 convolutions in TF32 (10-bit mantissa) on tensor cores. FP32 with TF32 allowed is 2.27 ms;
with `--noTF32` it is 2.45 ms. Both are reported so the FP32 baseline is not flattered or
handicapped silently.

**"Entropy vs max calibration?"** Max keeps the full observed range, so a few outlier
activations stretch the scale and waste resolution: −1.85 AP on YOLOX, and −38.7 mIoU on
MobileNetV3 where hard-swish outputs have long tails. Entropy clips the range to minimise KL
divergence: −0.71 AP.

**"How did you measure accuracy differences this small?"** Paired bootstrap over the 4,500
evaluation images, 1,000 resamples, reusing pycocotools' per-image matches. FP16's change
(−0.01 AP, CI −0.04 to +0.01) is not distinguishable from zero; INT8's is.

**"Did quantization-aware training fix the MobileNetV3 INT8 loss?"** Partly, and the way it
failed is the interesting part. Three epochs of self-distillation from the FP32 model took the
fully quantized model from 64.9 to 68.4 mIoU (FP32: 69.1). But the training tool puts Q/DQ only
on convolution inputs and weights, and TensorRT builds a 1.33 ms engine from that layout, slower
than FP32 (1.00 ms). Re-quantizing the trained weights with the layout the fast engines use
keeps the speed (0.75 to 0.81 ms) but only about one point of the gain. FP16 (69.1 mIoU,
0.59 ms) still beats every INT8 row, so the recommendation did not change.

**"Tell me about a bug you root-caused."** ONNX Runtime's TensorRT provider returned NaN for the
quantized MobileNetV3 model that native TensorRT ran correctly. Running with CPU fallback
disabled turned the silent wrong answer into a hard error, and the node placement showed 46
DequantizeLinear nodes on the CPU that do not exist in the ONNX file. Bisecting ORT's graph
optimization level showed its own optimizer creates them (bias dequantize nodes TensorRT's
parser rejects), cutting the model into 47 subgraphs. With the optimizer off: one subgraph,
mIoU 65.0 against 64.9 native.

**"What would you do next?"** A real project model in place of the fallback segmentation
network, batching in the GPU pre/post-processing path, and QAT with a Q/DQ placement that
matches what TensorRT fuses, so the trained accuracy and the fast engine are the same file.

**"What are the limits of these results?"** One GPU, one driver, clocks unlocked (logged and
filtered, not locked). Phone accuracy is a 200-image functional check, not full validation.
Phone latency is AI Hub's minimum-of-runs statistic, labelled as such and not compared with a
GPU median.
