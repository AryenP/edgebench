#!/usr/bin/env bash
# Overnight GPU chain (run from WSL): everything that touches the GPU, strictly one job at a
# time so no timing run shares the GPU with a build. Progress in results/raw/logs/chain.log.
cd "$(dirname "$0")/.."
mkdir -p results/raw/logs
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }

# wait for any other container (quantization / engine build) to finish
while [ "$(docker ps -q | wc -l)" != "0" ]; do sleep 10; done
run quant        scripts/dk.sh -- bash scripts/quant_yolox.sh
run engines      scripts/dk.sh -- bash scripts/engines_yolox.sh
run trtexec      scripts/dk.sh -- bash edgebench/bench/trtexec_sweep.sh
run bench        scripts/dk.sh -- bash scripts/bench_gpu.sh
run eval         scripts/dk.sh -- bash scripts/eval_yolox.sh
run torch        scripts/dk.sh -- bash scripts/torch_baseline.sh
run seg          scripts/dk.sh -- bash scripts/seg_container.sh
run bootstrap    scripts/dk.sh -- python -m edgebench.eval.bootstrap \
  --base results/raw/dets/dets_yolox_s.trt_python.fp32.eval.json \
  --other results/raw/dets/dets_yolox_s.trt_python.fp16.eval.json \
          results/raw/dets/dets_yolox_s.trt_python.int8.entropy.eval.json \
          results/raw/dets/dets_yolox_s.trt_python.int8.max.eval.json \
          results/raw/dets/dets_yolox_s.trt_python.int8.headfp16.eval.json
step CHAIN_DONE
