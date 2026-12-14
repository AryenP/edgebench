#!/usr/bin/env bash
# Focus->conv check on Qualcomm's own YOLOX export. Usage: scripts/qc_focus.sh submit|collect
# Needs .venv-qaihm (uv venv + `uv pip install qai-hub-models` + YOLOX source) and `qai-hub configure`.
cd "$(dirname "$0")/.."
source .venv-qaihm/bin/activate
export PYTHONPATH="$PWD"
mkdir -p results/raw/logs
python -m edgebench.hub.qc_focus_check "$@" 2>&1 | tee -a results/raw/logs/qc_focus_$1.log | grep -vE "^\s*$" | tail -40
