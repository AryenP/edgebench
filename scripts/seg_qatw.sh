#!/usr/bin/env bash
# QAT weights + the standard ONNX-level Q/DQ placement (see edgebench/quant/qat_export_weights.py).
#   int8_qatw        : weights from the "full" QAT run, every layer quantized (entropy calibration)
#   int8_qatw_sefp16 : weights from the "sefp" QAT run, squeeze-excite kept in FP16
# Run inside the edgebench:qat image (it has both the training env and the bench env). Idempotent.
set -uo pipefail
cd /workspace/edgebench
M=lraspp_mnv3; A=artifacts; E=$A/engines_trt10; LOG=results/raw/logs; L=results/raw/layers
SE='/m/backbone/backbone\.(4|5|6|11|12|13|14|15)/block/block\.2/.*'
for T in full sefp; do
  [ -s $A/${M}_qatw_$T.fp32.onnx ] || /opt/quant/bin/python -m edgebench.quant.qat_export_weights --variant $T 2>/dev/null | grep -E "mIoU|loaded|dropped"
done
q() { # out src excludes...
  local OUT=$1 SRC=$2; shift 2
  [ -s $OUT ] && return
  /opt/quant/bin/python -m modelopt.onnx.quantization --onnx_path $SRC --quantize_mode int8 \
    --calibration_data_path $A/calib_$M.npy --calibration_method entropy --high_precision_dtype fp16 \
    --output_path $OUT "$@" > $LOG/quant_$(basename $OUT .onnx).log 2>&1
  echo "$OUT exit=$?"
}
q $A/$M.int8_qatw.onnx        $A/${M}_qatw_full.fp32.onnx
q $A/$M.int8_qatw_sefp16.onnx $A/${M}_qatw_sefp.fp32.onnx --nodes_to_exclude "$SE" "/m/classifier/scale/.*" "/m/classifier/Mul"
rm -f $A/*_named.onnx $A/*_opset19.onnx $A/*_reconciled.onnx
for V in qatw qatw_sefp16; do
  P=$E/$M.int8_$V.b1.plan
  [ -s $A/$M.int8_$V.onnx ] || { echo "MISSING onnx $V"; continue; }
  [ -s $P ] || trtexec --onnx=$A/$M.int8_$V.onnx --stronglyTyped --saveEngine=$P --skipInference \
    --profilingVerbosity=detailed --exportLayerInfo=$L/layers_$M.int8_$V.b1.trt10.json \
    --timingCacheFile=$A/timing_trt10.cache > $LOG/build_$M.int8_$V.b1.trt10.log 2>&1
  [ -s $P ] || { rm -f $P; echo "BUILD FAILED $V"; grep -E "\[E\]" $LOG/build_$M.int8_$V.b1.trt10.log | head -3 | cut -c1-250; continue; }
  TAG="$M.trt_python.int8.$V.eval"
  [ -f results/raw/rows/acc.$TAG.mIoU.json ] || python -m edgebench.eval.seg_eval --backend trt_python --precision int8 \
    --variant $V --path $P 2>>$LOG/acc_$TAG.log | tail -1
done
MODEL=$M TAG=trt10 bash edgebench/bench/trtexec_sweep.sh | grep -E "qatw" | tail -8
echo SEG_QATW_DONE
