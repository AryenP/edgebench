#!/usr/bin/env bash
# Third pass: PyTorch eager baseline, CUDA-graph cross-check runs, re-measure noisy configs, report.
cd "$(dirname "$0")/.."
LOG=results/raw/logs/chain.log
F='^$|NVIDIA|TensorRT is|Copyright|license|found at|https|install_opensource|plugins|GOVERNING|Various|run /opt|====='
step() { echo "### $(date +%H:%M:%S) $*" >> $LOG; }
run() { step "START $1"; shift; "$@" 2>&1 | grep -vE "$F" >> $LOG; step "END"; }
while ! grep -q CHAIN2_DONE $LOG; do sleep 20; done
run torch      scripts/dk.sh -- bash scripts/torch_baseline.sh
run graph      scripts/dk.sh -- bash scripts/bench_graph.sh
for pass in 1 2; do
  run noisy$pass scripts/dk.sh -- python scripts/rerun_noisy.py
  run rebench$pass scripts/dk.sh -- bash scripts/bench_gpu.sh
  run reseg$pass scripts/dk.sh -- bash -c "MODEL=lraspp_mnv3 INPUT=artifacts/sample_lraspp_mnv3.npy bash scripts/bench_gpu.sh | grep -v MISSING"
  run regraph$pass scripts/dk.sh -- bash scripts/bench_graph.sh
done
run report     scripts/dk.sh -- bash scripts/report.sh
step CHAIN3_DONE
