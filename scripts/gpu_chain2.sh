#!/usr/bin/env bash
# Follow-up chain: waits for gpu_chain.sh, then fills what its first pass could not
# (ORT CPU INT8 model after the OOM fix), re-runs the idempotent bench/eval, and reports.
cd "$(dirname "$0")/.."
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }
while ! grep -q CHAIN_DONE $LOG; do sleep 20; done
run int8_ort   scripts/dk.sh -- bash -c "rm -f artifacts/*.pre.onnx; python -m edgebench.quant.int8_ort"
run bench2     scripts/dk.sh -- bash scripts/bench_gpu.sh
run eval2      scripts/dk.sh -- bash scripts/eval_yolox.sh
run seg2       scripts/dk.sh -- bash scripts/seg_container.sh
run report     scripts/dk.sh -- bash scripts/report.sh
step CHAIN2_DONE
