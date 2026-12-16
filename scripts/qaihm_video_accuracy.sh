#!/usr/bin/env bash
# Kinetics-400 accuracy of the compiled w8a8 TFLite video classifiers, stock and rewritten, on
# Galaxy S25, through qai_hub_models' own evaluator (its dataset split, preprocessing, multi-view
# metric and quantized-input handling). The fp32 PyTorch accuracy is computed with each stock run.
#   CALIB=bundled  the models qc_video_matrix.py timed (8 calibration clips from the bundled video)
#   CALIB=kinetics the models from qc_video_kinetics_quant.py (100 Kinetics-400 calibration views)
#   scripts/qaihm_video_accuracy.sh [model_id ...]      (default: all three)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-qaihm/bin/python
CALIB=${CALIB:-bundled}
NUM_SAMPLES=${NUM_SAMPLES:-500}   # views; 5 views per video
SEED=${SEED:-0}
TAG=w8a8; [ "$CALIB" = kinetics ] && TAG=w8a8k
mkdir -p results/raw/logs
for MODEL_ID in ${@:-resnet_2plus1d resnet_mixed resnet_3d}; do
  for VARIANT in stock conv2d; do
    LOG=results/raw/logs/qaihm_eval_${MODEL_ID}_${VARIANT}_${TAG}_tflite_S25.log
    [ -s "$LOG" ] && grep -q "on-device accuracy on $NUM_SAMPLES samples" "$LOG" && { echo "done: $LOG"; continue; }
    HUB_ID=$($PY - "$MODEL_ID" "$VARIANT" "$CALIB" <<'EOF'
import json, sys
import qai_hub as hub
model_id, variant, calib = sys.argv[1:]
if calib == "kinetics":
    print(json.load(open("results/raw/qc_video_kinetics_quant_state.json"))[f"{model_id}.{variant}"]["hub_model"])
else:
    state = json.load(open("results/raw/qc_video_matrix_state.json"))
    print(hub.get_job(state[f"{model_id}.{variant}"]["compile.w8a8.TFLITE.S25"]).get_target_model().model_id)
EOF
)
    SKIP=""; [ "$VARIANT" = conv2d ] && SKIP="--skip-torch-accuracy"
    echo "== $MODEL_ID $VARIANT $CALIB hub model $HUB_ID"
    .venv-qaihm/bin/qai-hub-models evaluate "$MODEL_ID" --runtime tflite --precision w8a8 --hub-model-id "$HUB_ID" \
      --device "Samsung Galaxy S25 (Family)" --num-samples "$NUM_SAMPLES" --samples-per-job 250 --seed "$SEED" \
      --use-dataset-cache $SKIP > "$LOG" 2>&1
    echo "exit=$? $(grep -iE "accuracy on" "$LOG" | tail -2 | tr '\n' ' ')"
  done
done
