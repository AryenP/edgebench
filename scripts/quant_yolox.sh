#!/usr/bin/env bash
# Precision variants for YOLOX-s (run inside the bench container). Idempotent.
# ModelOpt lives in /opt/quant (its onnxruntime pin conflicts with the bench env).
set -uo pipefail
cd /workspace/edgebench
A=artifacts
LOG=results/raw/logs; mkdir -p $LOG
QPY=/opt/quant/bin/python

# FP16 graph, FP32 I/O (replaces the removed --fp16 builder flag)
for B in "" ".b8" ".b32"; do
  IN=$A/yolox_s.fp32$B.onnx; OUT=$A/yolox_s.fp16$B.onnx
  [ -s $OUT ] && continue
  $QPY -m modelopt.onnx.autocast --onnx_path $IN --output_path $OUT --keep_io_types > $LOG/autocast$B.log 2>&1 \
    || $QPY -m modelopt.onnx.autocast --onnx_path $IN --output_path $OUT > $LOG/autocast$B.log 2>&1
  echo "fp16$B: $(ls -la $OUT 2>&1)"
done

q() { # name, input onnx, calib npy, extra args...
  local OUT=$A/yolox_s.$1.onnx; local IN=$2; local CAL=$3; shift 3
  [ -s $OUT ] && { echo "skip $OUT"; return; }
  $QPY -m modelopt.onnx.quantization --onnx_path $IN \
    --quantize_mode int8 --calibration_data_path $CAL \
    --high_precision_dtype fp16 --output_path $OUT "$@" > $LOG/quant_$(basename $OUT .onnx).log 2>&1
  echo "$OUT: exit=$? $(ls -la $OUT 2>&1 | awk '{print $5}')"
}
q int8_entropy  $A/yolox_s.fp32.onnx $A/calib_yolox.npy --calibration_method entropy
q int8_max      $A/yolox_s.fp32.onnx $A/calib_yolox.npy --calibration_method max
q int8_headfp16 $A/yolox_s.fp32.onnx $A/calib_yolox.npy --calibration_method entropy --nodes_to_exclude "/head/.*"

# Static batch-8/32 models for the sweep: the calibration set must be a whole number of
# batches, so they use the first 496 / 480 of the same 500 calibration images.
for B in 8 32; do
  [ -s $A/yolox_s.int8_entropy.b$B.onnx ] && continue
  N=$(( 500 / B * B ))
  python -c "import numpy as np; a=np.load('$A/calib_yolox.npy', mmap_mode='r'); np.save('$A/calib_tmp.npy', np.ascontiguousarray(a[:$N]).reshape(-1, $B, 3, 640, 640).reshape($N, 3, 640, 640))"
  q int8_entropy.b$B $A/yolox_s.fp32.b$B.onnx $A/calib_tmp.npy --calibration_method entropy
  rm -f $A/calib_tmp.npy
done

python -m edgebench.quant.int8_ort > $LOG/quant_int8_ort.log 2>&1; echo "int8_ort exit=$?"
rm -f $A/*_named.onnx $A/*_opset19.onnx $A/*_reconciled.onnx
ls -la $A/*.onnx
