#!/usr/bin/env bash
# Accuracy per backend x precision on the 4,500-image eval split (+ FP32 on all 5,000 once).
# Run inside the bench container. Idempotent.
set -uo pipefail
cd /workspace/edgebench
M=yolox_s; A=artifacts; E=$A/engines_trt10; LOG=results/raw/logs; mkdir -p $LOG

ev() { # backend precision variant path [split]
  local BK=$1 P=$2 V=$3 PATH_=$4 S=${5:-eval}
  [ -f "$PATH_" ] || { echo "MISSING $PATH_"; return; }
  local TAG="$M.$BK.$P${V:+.$V}.$S"
  [ -f results/raw/rows/acc.$TAG.mAP50.json ] && { echo "skip $TAG"; return; }
  python -m edgebench.eval.coco_eval --model $M --backend $BK --precision $P --variant "$V" --path $PATH_ --split $S \
    2>>$LOG/acc_$TAG.log | tail -1
}
ev ort_cpu    fp32 ""        $A/$M.fp32.onnx all
ev trt_python fp32 ""        $E/$M.fp32.b1.plan
ev trt_python fp16 ""        $E/$M.fp16.b1.plan
ev trt_python int8 entropy   $E/$M.int8_entropy.b1.plan
ev trt_python int8 max       $E/$M.int8_max.b1.plan
ev trt_python int8 headfp16  $E/$M.int8_headfp16.b1.plan
ev ort_trt    fp32 ""        $A/$M.fp32.onnx
ev ort_trt    fp16 ""        $A/$M.fp32.onnx
ev ort_trt    int8 entropy   $A/$M.int8_entropy.onnx
ev ort_trt    int8 headfp16  $A/$M.int8_headfp16.onnx
ev ort_cuda   fp32 ""        $A/$M.fp32.onnx
ev ort_cuda   fp16 ""        $A/$M.fp16.onnx
ev ort_cuda   int8 entropy   $A/$M.int8_entropy.onnx
ev ort_cuda   int8 headfp16  $A/$M.int8_headfp16.onnx
ev ort_cpu    fp32 ""        $A/$M.fp32.onnx
ev ort_cpu    int8 ort       $A/$M.int8_ort.onnx
echo EVAL_DONE
