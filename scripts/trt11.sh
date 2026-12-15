#!/usr/bin/env bash
# TensorRT 11 column: rebuild the engines from the same ONNX files in the TensorRT 11 image and
# time them with trtexec (same protocol as TensorRT 10). Run inside edgebench:trt11. Idempotent.
set -uo pipefail
cd /workspace/edgebench
export TAG=trt11
A=artifacts; E=$A/engines_$TAG; L=results/raw/layers; LOG=results/raw/logs
mkdir -p $E $L $LOG
python -c "import tensorrt as t; print('tensorrt', t.__version__)"
bash scripts/engines_yolox.sh | grep -E "exit=|MISSING|skip"
M=lraspp_mnv3
for S in fp32 fp16 int8_entropy int8_sefp16 int8_qatw_sefp16; do
  P=$E/$M.$S.b1.plan
  [ -s $P ] && continue
  trtexec --onnx=$A/$M.$S.onnx --saveEngine=$P --skipInference --profilingVerbosity=detailed \
    --exportLayerInfo=$L/layers_$M.$S.b1.$TAG.json --timingCacheFile=$A/timing_$TAG.cache > $LOG/build_$M.$S.b1.$TAG.log 2>&1
  echo "$P exit=$? $(ls -la $P 2>/dev/null | awk '{print $5}')"
done
MODEL=yolox_s bash edgebench/bench/trtexec_sweep.sh | grep -vE "GPU Compute" | tail -40
MODEL=$M bash edgebench/bench/trtexec_sweep.sh | grep -vE "GPU Compute" | tail -20
echo TRT11_DONE
