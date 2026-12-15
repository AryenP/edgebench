#!/usr/bin/env bash
# ORT TensorRT EP on the quantized LRASPP with ORT's graph optimizer disabled (the fix for the
# mIoU-0.0 row; see scripts/debug_ort_trt_seg*.py). Accuracy on the full val set + latency x3.
# Run inside the bench container. Idempotent.
set -uo pipefail
cd /workspace/edgebench
export EDGEBENCH_ORT_DISABLE_OPT=1
M=lraspp_mnv3; A=artifacts; LOG=results/raw/logs
TAG="$M.ort_trt.int8.entropy_noopt.eval"
[ -f results/raw/rows/acc.$TAG.mIoU.json ] || python -m edgebench.eval.seg_eval --backend ort_trt --precision int8 \
  --variant entropy_noopt --path $A/$M.int8_entropy.onnx 2>>$LOG/acc_$TAG.log | tail -1
for r in 0 1 2; do
  [ -f results/raw/rows/lat.$M.ort_trt.int8.entropy_noopt.b1.S1.r$r.json ] && continue
  python -c "from edgebench.bench import gpu_state; gpu_state.wait_cool(60)" 2>/dev/null
  python -m edgebench.bench.latency --model $M --backend ort_trt --precision int8 --variant entropy_noopt \
    --path $A/$M.int8_entropy.onnx --repeat $r --input $A/sample_$M.npy 2>>$LOG/lat_$M.ort_trt.int8.entropy_noopt.log | tail -2
done
echo ORT_NOOPT_DONE
