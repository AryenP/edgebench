#!/usr/bin/env bash
# Lint, format-check and unit-test the hub utilities. RUFF_CONFIG may point at another ruff.toml.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-qaihm/bin/python
FILES="edgebench/hub/conv3d_as_conv2d.py edgebench/hub/tinyvit_rank4.py edgebench/hub/tflite_op_audit.py edgebench/hub/qc_scout.py edgebench/hub/qc_video_matrix.py edgebench/hub/qc_rank5_ops.py edgebench/hub/qc_video_ondevice.py edgebench/hub/qc_mobilesam.py edgebench/hub/qaihm_rank4_plugin.py edgebench/hub/qaihm_video_check.py edgebench/hub/qaihm_video_accuracy.py edgebench/hub/qc_video_kinetics_quant.py tests"
CFG=${RUFF_CONFIG:+--config $RUFF_CONFIG}
$PY -m ruff format $CFG ${CHECK_ONLY:+--check} $FILES
$PY -m ruff check $CFG $FILES
$PY -m pytest tests -q -W ignore::pytest.PytestRemovedIn10Warning
