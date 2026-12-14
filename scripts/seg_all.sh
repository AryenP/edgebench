#!/usr/bin/env bash
# Segmentation model end to end: export + G1 + caches (tools venv), then quantize, engines,
# latency, mIoU and the INT8 ablation (bench container).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/seg_tools.sh
scripts/dk.sh -- bash scripts/seg_container.sh
scripts/dk.sh -- bash scripts/seg_ablate.sh
