#!/usr/bin/env bash
cd "$(dirname "$0")/.."
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }
run seg_qat   scripts/dk.sh -- bash scripts/seg_qat_engines.sh
run ort_noopt scripts/dk.sh -- bash scripts/ort_trt_noopt.sh
step CHAIN8_DONE
