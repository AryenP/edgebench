#!/usr/bin/env bash
# Paired-bootstrap 95% CIs for the AP change of every TensorRT engine vs the FP32 engine.
cd /workspace/edgebench
D=results/raw/dets/dets_yolox_s.trt_python
python -m edgebench.eval.bootstrap --base $D.fp32.eval.json \
  --other $D.fp16.eval.json $D.int8.entropy.eval.json $D.int8.max.eval.json $D.int8.headfp16.eval.json
