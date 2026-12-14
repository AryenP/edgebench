#!/usr/bin/env bash
# Usage: scripts/hub.sh submit|collect [--models ...] [--compute-unit npu|all]
cd "$(dirname "$0")/.."
source .venv-tools/bin/activate
export PYTHONPATH="$PWD"
mkdir -p results/raw/logs
python -m edgebench.hub.hub_jobs "$@" 2>&1 | tee -a results/raw/logs/hub_$1.log | grep -vE "^\s*$" | tail -40
