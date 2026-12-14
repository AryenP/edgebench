#!/usr/bin/env bash
# Fifth pass: segmentation INT8 ablation, then report.
cd "$(dirname "$0")/.."
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }
while ! grep -q CHAIN4_DONE $LOG; do sleep 20; done
run seg_ablate scripts/dk.sh -- bash scripts/seg_ablate.sh
run e2e        scripts/dk.sh -- bash scripts/bench_e2e.sh
run report     scripts/dk.sh -- bash scripts/report.sh
step CHAIN5_DONE
