#!/usr/bin/env bash
# Scope S3 with decode / letterbox / NMS on the GPU (edgebench.bench.e2e_gpu), 3 fresh processes
# each, plus mAP through the same pipeline. Run in the bench container:
#   scripts/dk.sh -- bash scripts/bench_e2e_gpu.sh          (SMOKE=1 for a 60-image functional check)
set -uo pipefail
cd /workspace/edgebench
PY=/opt/quant/bin/python
TV=$($PY -c "import torch; v=torch.__version__.split('+')[0].split('.'); print(f'0.{int(v[1])+14}')" 2>/dev/null)
/opt/quant/bin/pip install -q --no-deps "torchvision==$TV.*" 2>&1 | tail -1
/opt/quant/bin/pip install -q pillow opencv-python-headless pycocotools nvidia-ml-py psutil 2>&1 | tail -1
export PYTHONPATH=/workspace/edgebench
E=artifacts/engines_trt10; LOG=results/raw/logs; mkdir -p $LOG results/raw/times results/raw/rows

if [ -n "${SMOKE:-}" ]; then
  $PY -m edgebench.bench.e2e_gpu --precision fp16 --path $E/yolox_s.fp16.b1.plan --pipeline gpu --eval --limit 60
  $PY -m edgebench.bench.e2e_gpu --precision fp16 --path $E/yolox_s.fp16.b1.plan --pipeline hybrid --eval --limit 60
  exit 0
fi

e() { # precision variant plan
  [ -s "$3" ] || return
  local TAG="yolox_s.trt_python_graph.$1${2:+.$2}.b1"
  for P in gpu hybrid; do
    for r in 0 1 2; do
      [ -f results/raw/rows/lat.$TAG.S3-$P.r$r.json ] && continue
      $PY -c "from edgebench.bench import gpu_state; gpu_state.wait_cool(60)" 2>/dev/null
      $PY -m edgebench.bench.e2e_gpu --precision $1 --variant "$2" --path $3 --pipeline $P --repeat $r 2>>$LOG/e2e_gpu_$TAG.log | tail -1
    done
  done
}
acc() { # precision variant plan pipeline
  local B=trt_gpu_pipeline; [ "$4" = hybrid ] && B=trt_hybrid_pipeline
  [ -f results/raw/rows/acc.yolox_s.$B.$1${2:+.$2}.eval.mAP50.json ] && return
  $PY -m edgebench.bench.e2e_gpu --precision $1 --variant "$2" --path $3 --pipeline $4 --eval 2>>$LOG/e2e_gpu_acc.log | tail -1
}
e fp32 ""       $E/yolox_s.fp32.b1.plan
e fp16 ""       $E/yolox_s.fp16.b1.plan
e int8 entropy  $E/yolox_s.int8_entropy.b1.plan
e int8 headfp16 $E/yolox_s.int8_headfp16.b1.plan
acc fp32 ""      $E/yolox_s.fp32.b1.plan gpu
acc fp32 ""      $E/yolox_s.fp32.b1.plan hybrid
acc fp16 ""      $E/yolox_s.fp16.b1.plan gpu
acc int8 entropy $E/yolox_s.int8_entropy.b1.plan gpu
echo E2E_GPU_DONE
