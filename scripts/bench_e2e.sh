#!/usr/bin/env bash
# Scope S3 (end-to-end) for the YOLOX-s TensorRT engines, 3 fresh processes each. Run in the bench container.
set -uo pipefail
cd /workspace/edgebench
E=artifacts/engines_trt10; LOG=results/raw/logs
e() { # precision variant plan
  [ -s "$3" ] || return
  local TAG="yolox_s.trt_python_graph.$1${2:+.$2}.b1"
  for r in 0 1 2; do
    [ -f results/raw/rows/lat.$TAG.S3.r$r.json ] && continue
    python -m edgebench.bench.e2e --precision $1 --variant "$2" --path $3 --repeat $r 2>>$LOG/e2e_$TAG.log | tail -1
  done
}
e fp32 ""       $E/yolox_s.fp32.b1.plan
e fp16 ""       $E/yolox_s.fp16.b1.plan
e int8 entropy  $E/yolox_s.int8_entropy.b1.plan
e int8 headfp16 $E/yolox_s.int8_headfp16.b1.plan
echo E2E_DONE
