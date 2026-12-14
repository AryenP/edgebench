#!/usr/bin/env bash
# Quick sanity run of the runners on 200 eval images (also feeds gate G2). Inside the bench container.
cd /workspace/edgebench
E=artifacts/engines_trt10
python - <<'EOF'
import json
L = json.load(open("results/raw/layers/layers_yolox_s.fp16.b1.trt10.json"))
print(type(L), list(L.keys()) if isinstance(L, dict) else len(L))
ls = L["Layers"] if isinstance(L, dict) else L
print(len(ls)); print(json.dumps(ls[0], indent=0)[:900]); print(json.dumps(ls[len(ls)//2], indent=0)[:900])
EOF
for v in fp32 fp16 int8_entropy; do
  [ -s $E/yolox_s.$v.b1.plan ] && python -m edgebench.eval.coco_eval --backend trt_python --precision ${v%%_*} --variant smoke_$v \
    --path $E/yolox_s.$v.b1.plan --limit 200 2>&1 | tail -1
done
rm -f results/raw/rows/acc.*smoke_* results/raw/dets/*smoke_*
python -m edgebench.bench.latency --model yolox_s --backend trt_python --precision fp16 --variant smoke --path $E/yolox_s.fp16.b1.plan --iters 300 2>&1 | tail -2
python -m edgebench.bench.latency --model yolox_s --backend ort_cuda --precision fp32 --variant smoke --path artifacts/yolox_s.fp32.onnx --iters 200 2>&1 | tail -2
rm -f results/raw/rows/lat.*smoke* results/raw/times/*smoke*
