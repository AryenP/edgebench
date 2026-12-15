#!/usr/bin/env bash
# Focus->conv on Qualcomm's YOLOX recipe: 2 sizes x float/w8a8 x S25/S24/S23. Usage: scripts/qc_matrix.sh submit|collect
cd "$(dirname "$0")/.."
source .venv-qaihm/bin/activate
export PYTHONPATH="$PWD"
mkdir -p results/raw/logs
python -m edgebench.hub.qc_focus_matrix "$@" 2>&1 | grep -v "⏳" | tee -a results/raw/logs/qc_matrix_$1.log | grep -vE "^\s*$|WARNING|deprecated|Random data|To see the status|workbench.aihub" | tail -40
