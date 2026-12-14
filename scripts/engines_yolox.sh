#!/usr/bin/env bash
# Build strongly typed TensorRT engines from the precision-specific ONNX files.
# Run inside a TensorRT container. TAG distinguishes TRT versions (trt10 | trt11).
set -uo pipefail
cd /workspace/edgebench
TAG=${TAG:-trt10}
A=artifacts; E=$A/engines_$TAG; L=results/raw/layers; LOG=results/raw/logs
mkdir -p $E $L $LOG
TRTEXEC=$(command -v trtexec || ls /opt/tensorrt/bin/trtexec /usr/src/tensorrt/bin/trtexec 2>/dev/null | head -1)
ST="--stronglyTyped"; [ "$TAG" = trt11 ] && ST=""   # TRT 11 is always strongly typed

build() { # onnx-stem  plan-stem  extra...
  local ONNX=$A/$1.onnx PLAN=$E/$2.plan; shift 2
  [ -f $PLAN ] && { echo "skip $PLAN"; return; }
  [ -f $ONNX ] || { echo "MISSING $ONNX"; return; }
  $TRTEXEC --onnx=$ONNX $ST --saveEngine=$PLAN --skipInference \
    --profilingVerbosity=detailed --exportLayerInfo=$L/layers_$(basename $PLAN .plan).$TAG.json \
    --timingCacheFile=$A/timing_$TAG.cache "$@" > $LOG/build_$(basename $PLAN .plan).$TAG.log 2>&1
  echo "$PLAN exit=$? $(ls -la $PLAN 2>/dev/null | awk '{print $5}')"
}
build yolox_s.fp32          yolox_s.fp32.b1
build yolox_s.fp32          yolox_s.fp32_notf32.b1 --noTF32
build yolox_s.fp16          yolox_s.fp16.b1
build yolox_s.int8_entropy  yolox_s.int8_entropy.b1
build yolox_s.int8_max      yolox_s.int8_max.b1
build yolox_s.int8_headfp16 yolox_s.int8_headfp16.b1
for B in 8 32; do
  build yolox_s.fp16.b$B         yolox_s.fp16.b$B
  build yolox_s.int8_entropy.b$B yolox_s.int8_entropy.b$B
done
ls -la $E
