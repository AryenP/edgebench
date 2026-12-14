#!/usr/bin/env bash
# TensorRT python harness with CUDA graph + spin-wait (cross-check of trtexec), 3 fresh processes each.
set -uo pipefail
cd /workspace/edgebench
E=artifacts/engines_trt10; LOG=results/raw/logs
g() { # model precision variant plan input
  [ -s "$4" ] || return
  local TAG="$1.trt_python_graph.$2${3:+.$3}.b1"
  for r in 0 1 2; do
    [ -f results/raw/rows/lat.$TAG.S1.r$r.json ] && continue
    python -c "from edgebench.bench import gpu_state; gpu_state.wait_cool(60)" 2>/dev/null
    python -m edgebench.bench.latency --model $1 --backend trt_python_graph --precision $2 --variant "$3" \
      --path $4 --repeat $r --scopes S1 --input $5 2>>$LOG/lat_$TAG.log | tail -1
  done
}
Y=artifacts/cache_eval_u8.npy
g yolox_s fp32 ""        $E/yolox_s.fp32.b1.plan $Y
g yolox_s fp16 ""        $E/yolox_s.fp16.b1.plan $Y
g yolox_s int8 entropy   $E/yolox_s.int8_entropy.b1.plan $Y
g yolox_s int8 headfp16  $E/yolox_s.int8_headfp16.b1.plan $Y
S=artifacts/sample_lraspp_mnv3.npy
g lraspp_mnv3 fp32 ""      $E/lraspp_mnv3.fp32.b1.plan $S
g lraspp_mnv3 fp16 ""      $E/lraspp_mnv3.fp16.b1.plan $S
g lraspp_mnv3 int8 entropy $E/lraspp_mnv3.int8_entropy.b1.plan $S
