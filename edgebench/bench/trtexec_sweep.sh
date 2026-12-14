#!/usr/bin/env bash
# trtexec timing of every engine for one TRT version: 3 repeats (fresh processes),
# warm-up 2 s, 20 s duration, CUDA graphs, spin-wait, no data transfers, plus one
# separate per-layer profile run. Usage: TAG=trt10 MODEL=yolox_s trtexec_sweep.sh
set -uo pipefail
cd /workspace/edgebench
TAG=${TAG:-trt10}; MODEL=${MODEL:-yolox_s}; REPEATS=${REPEATS:-3}
E=artifacts/engines_$TAG; R=results/raw/trtexec; LOG=results/raw/logs
mkdir -p $R $LOG
TRTEXEC=$(command -v trtexec || ls /opt/tensorrt/bin/trtexec /usr/src/tensorrt/bin/trtexec 2>/dev/null | head -1)
FLAGS="--useCudaGraph --useSpinWait --noDataTransfers"; [ "$TAG" = trt11 ] && FLAGS=""  # defaults on TRT 11
for PLAN in $E/$MODEL.*.plan; do
  S=$(basename $PLAN .plan)
  for r in $(seq 0 $((REPEATS-1))); do
    OUT=$R/times_$S.$TAG.r$r.json
    [ -f $OUT ] && continue
    python -m edgebench.bench.gpu_state > $R/gpu_$S.$TAG.r$r.pre.json 2>/dev/null
    $TRTEXEC --loadEngine=$PLAN --warmUp=2000 --duration=20 $FLAGS --exportTimes=$OUT \
      > $LOG/trtexec_$S.$TAG.r$r.log 2>&1
    python -m edgebench.bench.gpu_state > $R/gpu_$S.$TAG.r$r.post.json 2>/dev/null
    grep -E "GPU Compute Time: min" $LOG/trtexec_$S.$TAG.r$r.log | sed "s/^/$S r$r /"
  done
  P=results/raw/profiles/profile_$S.$TAG.json; mkdir -p results/raw/profiles
  [ -f $P ] || $TRTEXEC --loadEngine=$PLAN --warmUp=2000 --duration=10 --noDataTransfers --dumpProfile \
      --separateProfileRun --exportProfile=$P > $LOG/trtexec_profile_$S.$TAG.log 2>&1
done
python -m edgebench.bench.parse_trtexec --tag $TAG --model $MODEL
