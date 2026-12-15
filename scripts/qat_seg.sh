#!/usr/bin/env bash
# Quantization-aware training for LRASPP (both variants). Run in the edgebench:qat image:
#   scripts/dk.sh edgebench:qat -- bash scripts/qat_seg.sh
set -uo pipefail
cd /workspace/edgebench
LOG=results/raw/logs; mkdir -p $LOG
for V in full sefp; do
  S=int8_qat; [ $V = sefp ] && S=int8_qat_sefp
  [ -f artifacts/lraspp_mnv3.$S.onnx ] && { echo "skip $V"; continue; }
  /opt/quant/bin/python -u -m edgebench.quant.qat_seg --variant $V > $LOG/qat_lraspp_$V.log 2>&1
  grep -E "teacher|after calibration|after QAT" $LOG/qat_lraspp_$V.log
done
echo QAT_DONE
