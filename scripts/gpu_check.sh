#!/usr/bin/env bash
# Section 3.2 GPU visibility checks (2)-(4); (1) is appended from Windows.
cd "$(dirname "$0")/.."
mkdir -p results/env
O=results/env/gpu_check.txt
{
echo "===== (2) WSL2 Ubuntu: /usr/lib/wsl/lib/nvidia-smi ====="
/usr/lib/wsl/lib/nvidia-smi
echo "===== (3) container: cuda-sample nbody ====="
docker run --rm --gpus=all nvcr.io/nvidia/k8s/cuda-sample:nbody nbody -gpu -benchmark 2>&1 | tail -12
echo "===== (4) bench base image nvcr.io/nvidia/tensorrt:26.05-py3 ====="
docker run --rm --gpus all nvcr.io/nvidia/tensorrt:26.05-py3 bash -lc "nvidia-smi && (which trtexec || ls /opt/tensorrt/bin /usr/src/tensorrt/bin); python3 -c 'import tensorrt; print(\"tensorrt\", tensorrt.__version__)'; pip list 2>/dev/null | grep -iE 'cuda|tensorrt|numpy|onnx'" 2>&1 | grep -v "^$"
} > $O 2>&1
tail -45 $O
