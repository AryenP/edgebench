#!/usr/bin/env bash
# Latency (python harness) for one model across TRT-python / ORT TRT / ORT CUDA / ORT CPU.
# 3 repeats, each in a fresh process. Run inside the bench container. Idempotent per row file.
set -uo pipefail
cd /workspace/edgebench
MODEL=${MODEL:-yolox_s}; REPEATS=${REPEATS:-3}; INPUT=${INPUT:-artifacts/cache_eval_u8.npy}
A=artifacts; E=$A/engines_trt10; LOG=results/raw/logs; mkdir -p $LOG results/raw/rows

lat() { # backend precision variant path [batch] [scopes]
  local BK=$1 P=$2 V=$3 PATH_=$4 B=${5:-1} SC=${6:-S1,S2}
  [ -f "$PATH_" ] || { echo "MISSING $PATH_"; return; }
  local TAG="$MODEL.$BK.$P${V:+.$V}.b$B"
  for r in $(seq 0 $((REPEATS-1))); do
    [ -f results/raw/rows/lat.$TAG.S1.r$r.json ] && continue
    python -c "from edgebench.bench import gpu_state; gpu_state.wait_cool(60)" 2>/dev/null
    python -m edgebench.bench.latency --model $MODEL --backend $BK --precision $P --variant "$V" \
      --path $PATH_ --batch $B --repeat $r --scopes $SC --input $INPUT 2>>$LOG/lat_$TAG.log | tail -2
  done
}

# TensorRT native, python harness
lat trt_python fp32 ""         $E/$MODEL.fp32.b1.plan
lat trt_python fp32 notf32     $E/$MODEL.fp32_notf32.b1.plan
lat trt_python fp16 ""         $E/$MODEL.fp16.b1.plan
lat trt_python int8 entropy    $E/$MODEL.int8_entropy.b1.plan
lat trt_python int8 max        $E/$MODEL.int8_max.b1.plan
lat trt_python int8 headfp16   $E/$MODEL.int8_headfp16.b1.plan
for B in 8 32; do
  lat trt_python fp16 ""       $E/$MODEL.fp16.b$B.plan $B S1
  lat trt_python int8 entropy  $E/$MODEL.int8_entropy.b$B.plan $B S1
done
# ORT TensorRT EP (FP32 ONNX + EP flags; Q/DQ ONNX for INT8)
lat ort_trt fp32 ""            $A/$MODEL.fp32.onnx
lat ort_trt fp16 ""            $A/$MODEL.fp32.onnx
lat ort_trt int8 entropy       $A/$MODEL.int8_entropy.onnx
lat ort_trt int8 headfp16      $A/$MODEL.int8_headfp16.onnx
# ORT CUDA EP
lat ort_cuda fp32 ""           $A/$MODEL.fp32.onnx
lat ort_cuda fp16 ""           $A/$MODEL.fp16.onnx
lat ort_cuda int8 entropy      $A/$MODEL.int8_entropy.onnx
lat ort_cuda int8 headfp16     $A/$MODEL.int8_headfp16.onnx
# ORT CPU EP (FP16 = N/A)
lat ort_cpu fp32 ""            $A/$MODEL.fp32.onnx 1 S1
lat ort_cpu int8 ort           $A/$MODEL.int8_ort.onnx 1 S1
echo BENCH_GPU_DONE
