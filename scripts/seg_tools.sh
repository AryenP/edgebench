#!/usr/bin/env bash
# Tools-venv stage for the segmentation model: export, gate G1, VOC caches.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-tools/bin/activate
export PYTHONPATH="$PWD"
mkdir -p results/env artifacts
python -m edgebench.export.export_seg 2>&1 | grep -v Warning | tail -14
ls -la artifacts | grep -E "voc|lraspp"
