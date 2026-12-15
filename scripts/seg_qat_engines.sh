#!/usr/bin/env bash
# Engines, accuracy and latency for the QAT LRASPP models (artifacts from scripts/qat_seg.sh).
# The QAT export is Q/DQ + FP32; like the PTQ variants, everything that is not INT8 is cast to FP16
# (ModelOpt autocast) before the strongly typed build. If autocast cannot handle the Q/DQ graph,
# the FP32-remainder file is built instead and the row says so.
# Run inside the bench container. Idempotent.
set -uo pipefail
cd /workspace/edgebench
M=lraspp_mnv3; A=artifacts; E=$A/engines_trt10; LOG=results/raw/logs; L=results/raw/layers
for V in qat qat_sefp; do
  SRC=$A/$M.int8_$V.onnx
  [ -s $SRC ] || { echo "MISSING $SRC"; continue; }
  F16=$A/$M.int8_${V}_fp16rest.onnx
  [ -s $F16 ] || /opt/quant/bin/python -m modelopt.onnx.autocast --onnx_path $SRC --output_path $F16 --keep_io_types \
      > $LOG/autocast_$M.int8_$V.log 2>&1 || rm -f $F16
  P=$E/$M.int8_$V.b1.plan
  if [ ! -s $P ]; then
    USED=$SRC; NOTE=fp32rest
    if [ -s $F16 ]; then
      trtexec --onnx=$F16 --stronglyTyped --saveEngine=$P --skipInference --profilingVerbosity=detailed \
        --exportLayerInfo=$L/layers_$M.int8_$V.b1.trt10.json --timingCacheFile=$A/timing_trt10.cache \
        > $LOG/build_$M.int8_$V.b1.trt10.log 2>&1 && USED=$F16 && NOTE=fp16rest
      [ -s $P ] || rm -f $P
    fi
    [ -s $P ] || trtexec --onnx=$SRC --stronglyTyped --saveEngine=$P --skipInference --profilingVerbosity=detailed \
        --exportLayerInfo=$L/layers_$M.int8_$V.b1.trt10.json --timingCacheFile=$A/timing_trt10.cache \
        > $LOG/build_$M.int8_$V.b1.trt10.log 2>&1
    echo "$V built from $USED ($NOTE)" | tee results/env/qat_engine_$V.txt
  fi
  echo "$P $(ls -la $P 2>/dev/null | awk '{print $5}')"
  TAG="$M.trt_python.int8.$V.eval"
  [ -f results/raw/rows/acc.$TAG.mIoU.json ] || python -m edgebench.eval.seg_eval --backend trt_python --precision int8 \
    --variant $V --path $P 2>>$LOG/acc_$TAG.log | tail -1
done
MODEL=$M TAG=trt10 bash edgebench/bench/trtexec_sweep.sh | tail -10
echo SEG_QAT_DONE
