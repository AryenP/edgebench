#!/usr/bin/env bash
# All Qualcomm AI Hub work: Focus->conv variant, profile jobs, on-device accuracy jobs.
# Needs `qai-hub configure` (token lives in ~/.qai_hub, never in the repo). Submission is
# idempotent (state in results/raw/hub_state.json); collection writes rows for finished jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
M="yolox_s yolox_s_focusconv lraspp_mnv3"
bash scripts/focusconv.sh
bash scripts/hub.sh submit --models $M
bash scripts/hub_acc.sh submit --models yolox_s yolox_s_focusconv
bash scripts/hub.sh collect --models $M
bash scripts/hub_acc.sh collect --models yolox_s yolox_s_focusconv
echo "AI Hub jobs queue on real devices: if anything above is 'not finished', run 'make hub' again later (submission is idempotent)."
