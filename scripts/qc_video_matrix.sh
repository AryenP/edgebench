#!/usr/bin/env bash
# Usage: scripts/qc_video_matrix.sh submit | collect [--wait]   (see edgebench/hub/qc_video_matrix.py)
cd "$(dirname "$0")/.."
source .venv-qaihm/bin/activate
mkdir -p results/raw/logs
python -m edgebench.hub.qc_video_matrix "$@" 2>&1 | grep -vE "Warning|warnings.warn|Waiting for|WARNING|submit_profile_job|Input data was not|Scheduled|workbench.aihub|^\s*$|\[0m|\[31m" | tee -a "results/raw/logs/qc_video_matrix_$1.log"
