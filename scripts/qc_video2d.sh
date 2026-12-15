#!/usr/bin/env bash
# Conv3d -> Conv2d check on Qualcomm's ResNet-(2+1)D (see edgebench/hub/qc_video2d.py).
# Usage: scripts/qc_video2d.sh submit | collect [--wait]
cd "$(dirname "$0")/.."
source .venv-qaihm/bin/activate
mkdir -p results/raw/logs
python -m edgebench.hub.qc_video2d "$@" 2>&1 | grep -vE "Warning|warnings.warn|Waiting for|^$" | tee -a results/raw/logs/qc_video2d_$1.log
