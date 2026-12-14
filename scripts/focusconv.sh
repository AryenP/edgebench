#!/usr/bin/env bash
# Export the Focus-as-conv YOLOX-s variant (tools venv) and submit it to AI Hub.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-tools/bin/activate
export PYTHONPATH="$PWD"
python -m edgebench.export.export_yolox_focusconv 2>&1 | grep -v Warning | tail -8
bash scripts/hub.sh submit --models yolox_s_focusconv | grep -E "^(quantize|compile|profile)|fail|Error" | tail -20
