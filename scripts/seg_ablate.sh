#!/usr/bin/env bash
# Segmentation INT8 ablation: which parts of LRASPP-MobileNetV3 have to stay FP16 to keep mIoU?
#   headfp16 : LRASPP head (classifier + final resize) in FP16
#   sefp16   : squeeze-excite blocks (block.2 of the inverted residuals + head scale branch) in FP16
#   sehead   : both
# Run inside the bench container. Idempotent.
set -uo pipefail
cd /workspace/edgebench
M=lraspp_mnv3; A=artifacts; E=$A/engines_trt10; LOG=results/raw/logs; L=results/raw/layers
q() { # name, exclude regexes...
  local OUT=$A/$M.int8_$1.onnx; shift
  [ -s $OUT ] && return
  /opt/quant/bin/python -m modelopt.onnx.quantization --onnx_path $A/$M.fp32.onnx --quantize_mode int8 \
    --calibration_data_path $A/calib_$M.npy --calibration_method entropy --high_precision_dtype fp16 \
    --output_path $OUT --nodes_to_exclude "$@" > $LOG/quant_$(basename $OUT .onnx).log 2>&1
  echo "$OUT exit=$?"
}
q headfp16 "/m/classifier/.*" "/m/Resize"
# squeeze-excite lives in block.2 only in these inverted-residual blocks (block.2 is the projection conv elsewhere)
SE='/m/backbone/backbone\.(4|5|6|11|12|13|14|15)/block/block\.2/.*'
q sefp16   "$SE" "/m/classifier/scale/.*" "/m/classifier/Mul"
q sehead   "$SE" "/m/classifier/.*" "/m/Resize"
[ -s $A/$M.int8_max.onnx ] || /opt/quant/bin/python -m modelopt.onnx.quantization --onnx_path $A/$M.fp32.onnx --quantize_mode int8 \
    --calibration_data_path $A/calib_$M.npy --calibration_method max --high_precision_dtype fp16 \
    --output_path $A/$M.int8_max.onnx > $LOG/quant_$M.int8_max.log 2>&1
rm -f $A/*_named.onnx $A/*_opset19.onnx $A/*_reconciled.onnx
for V in headfp16 sefp16 sehead max; do
  P=$E/$M.int8_$V.b1.plan
  [ -s $A/$M.int8_$V.onnx ] || continue
  [ -s $P ] || trtexec --onnx=$A/$M.int8_$V.onnx --stronglyTyped --saveEngine=$P --skipInference \
    --profilingVerbosity=detailed --exportLayerInfo=$L/layers_$M.int8_$V.b1.trt10.json \
    --timingCacheFile=$A/timing_trt10.cache > $LOG/build_$M.int8_$V.b1.trt10.log 2>&1
  TAG="$M.trt_python.int8.$V.eval"
  [ -f results/raw/rows/acc.$TAG.mIoU.json ] || python -m edgebench.eval.seg_eval --backend trt_python --precision int8 \
    --variant $V --path $P 2>>$LOG/acc_$TAG.log | tail -1
done
MODEL=$M TAG=trt10 bash edgebench/bench/trtexec_sweep.sh | tail -16
echo SEG_ABLATE_DONE
