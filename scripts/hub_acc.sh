#!/usr/bin/env bash
# Usage: scripts/hub_acc.sh submit|collect [--models ...] [--devices S25 S22]
cd "$(dirname "$0")/.."
source .venv-tools/bin/activate
export PYTHONPATH="$PWD"
mkdir -p results/raw/logs
python -m edgebench.hub.hub_accuracy "$@" 2>&1 | tee -a results/raw/logs/hub_acc_$1.log | grep -vE "^\s*$|Uploading|Hashing|WARNING|deprecat|\[0m|\[31m|Scheduled|https://|Downloading" | tail -30
