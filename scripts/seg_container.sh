#!/usr/bin/env bash
# Segmentation model inside the bench container: precision variants, engines, latency, mIoU.
set -uo pipefail
cd /workspace/edgebench
M=lraspp_mnv3; A=artifacts; E=$A/engines_trt10; LOG=results/raw/logs; L=results/raw/layers
mkdir -p $E $LOG $L

[ -f $A/$M.fp16.onnx ] || /opt/quant/bin/python -m modelopt.onnx.autocast --onnx_path $A/$M.fp32.onnx \
  --output_path $A/$M.fp16.onnx --keep_io_types > $LOG/autocast_$M.log 2>&1 \
  || /opt/quant/bin/python -m modelopt.onnx.autocast --onnx_path $A/$M.fp32.onnx --output_path $A/$M.fp16.onnx >> $LOG/autocast_$M.log 2>&1
[ -f $A/$M.int8_entropy.onnx ] || /opt/quant/bin/python -m modelopt.onnx.quantization --onnx_path $A/$M.fp32.onnx \
  --quantize_mode int8 --calibration_data_path $A/calib_$M.npy --calibration_method entropy \
  --high_precision_dtype fp16 --output_path $A/$M.int8_entropy.onnx > $LOG/quant_$M.int8_entropy.log 2>&1
python -m edgebench.quant.int8_ort --onnx $A/$M.fp32.onnx --calib $A/calib_$M.npy --out $A/$M.int8_ort.onnx \
  --input-name input --n 100 > $LOG/quant_$M.int8_ort.log 2>&1
ls -la $A/$M.*.onnx

for V in fp32 fp16 int8_entropy; do
  P=$E/$M.$V.b1.plan
  [ -f $P ] || trtexec --onnx=$A/$M.$V.onnx --stronglyTyped --saveEngine=$P --skipInference \
    --profilingVerbosity=detailed --exportLayerInfo=$L/layers_$M.$V.b1.trt10.json \
    --timingCacheFile=$A/timing_trt10.cache > $LOG/build_$M.$V.b1.trt10.log 2>&1
  echo "$P $(ls -la $P 2>/dev/null | awk '{print $5}')"
done

MODEL=$M TAG=trt10 bash edgebench/bench/trtexec_sweep.sh | tail -12
MODEL=$M INPUT=$A/sample_$M.npy bash scripts/bench_gpu.sh 2>&1 | grep -v MISSING

ev() { # backend precision variant path
  local TAG="$M.$1.$2${3:+.$3}.eval"
  [ -f results/raw/rows/acc.$TAG.mIoU.json ] && return
  [ -f "$4" ] || { echo "MISSING $4"; return; }
  python -m edgebench.eval.seg_eval --backend $1 --precision $2 --variant "$3" --path $4 2>>$LOG/acc_$TAG.log | tail -1
}
ev ort_cpu    fp32 ""       $A/$M.fp32.onnx
ev trt_python fp32 ""       $E/$M.fp32.b1.plan
ev trt_python fp16 ""       $E/$M.fp16.b1.plan
ev trt_python int8 entropy  $E/$M.int8_entropy.b1.plan
ev ort_trt    fp32 ""       $A/$M.fp32.onnx
ev ort_trt    fp16 ""       $A/$M.fp32.onnx
ev ort_trt    int8 entropy  $A/$M.int8_entropy.onnx
ev ort_cuda   fp32 ""       $A/$M.fp32.onnx
ev ort_cuda   fp16 ""       $A/$M.fp16.onnx
ev ort_cuda   int8 entropy  $A/$M.int8_entropy.onnx
ev ort_cpu    int8 ort      $A/$M.int8_ort.onnx
echo SEG_DONE
