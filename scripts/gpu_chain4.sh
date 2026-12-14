#!/usr/bin/env bash
# Fourth pass: ORT CPU INT8 models (chunked calibration), their latency + accuracy, report.
cd "$(dirname "$0")/.."
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }
while ! grep -q CHAIN3_DONE $LOG; do sleep 20; done
run int8_ort_y scripts/dk.sh -- bash -c "rm -f artifacts/*.pre.onnx; python -m edgebench.quant.int8_ort 2>&1 | tail -3"
run int8_ort_s scripts/dk.sh -- bash -c "python -m edgebench.quant.int8_ort --onnx artifacts/lraspp_mnv3.fp32.onnx --calib artifacts/calib_lraspp_mnv3.npy --out artifacts/lraspp_mnv3.int8_ort.onnx --input-name input --n 300 2>&1 | tail -3"
run bench4     scripts/dk.sh -- bash scripts/bench_gpu.sh
run eval4      scripts/dk.sh -- bash scripts/eval_yolox.sh
run seg4       scripts/dk.sh -- bash scripts/seg_container.sh
run report     scripts/dk.sh -- bash scripts/report.sh
step CHAIN4_DONE
