#!/usr/bin/env bash
cd "$(dirname "$0")/.."
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }
run clean      scripts/dk.sh -- bash -c "rm -f artifacts/lraspp_mnv3.int8_se*.onnx artifacts/engines_trt10/lraspp_mnv3.int8_se*.plan"
run e2e        scripts/dk.sh -- bash scripts/bench_e2e.sh
run torch_seg  scripts/dk.sh -- bash scripts/torch_baseline.sh
run seg_ablate scripts/dk.sh -- bash scripts/seg_ablate.sh
run report     scripts/dk.sh -- bash scripts/report.sh
step CHAIN6_DONE
