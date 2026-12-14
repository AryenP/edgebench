#!/usr/bin/env bash
# PyTorch eager GPU baseline (FP32 + autocast FP16), batch 1, 3 fresh-process repeats.
# Runs in the bench image's /opt/quant venv, which already ships a CUDA build of PyTorch
# (pulled in by nvidia-modelopt); the YOLOX source is mounted at /src/YOLOX.
set -uo pipefail
cd /workspace/edgebench
PY=/opt/quant/bin/python
TV=$($PY -c "import torch; v=torch.__version__.split('+')[0].split('.'); print(f'0.{int(v[1])+14}')" 2>/dev/null)
/opt/quant/bin/pip install -q --no-deps "torchvision==$TV.*" 2>&1 | tail -1
/opt/quant/bin/pip install -q pillow loguru tabulate thop opencv-python-headless psutil pycocotools 2>&1 | tail -1
export PYTHONPATH=/workspace/edgebench:/src/YOLOX
$PY -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available())"
for M in ${MODELS:-yolox_s lraspp_mnv3}; do
  for P in fp32 fp16; do
    for r in 0 1 2; do
      [ -f results/raw/rows/lat.$M.torch_eager.$P.b1.S1.r$r.json ] && continue
      $PY -c "from edgebench.bench import gpu_state; gpu_state.wait_cool(60)" 2>/dev/null
      $PY -m edgebench.runners.torch_runner --model $M --precision $P --repeat $r 2>>results/raw/logs/torch_$M.$P.log | tail -1
    done
  done
done
