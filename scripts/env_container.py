"""Versions inside the bench container, as one JSON line (called by env_capture.sh)."""
import json
import subprocess

import numpy
import onnx
import onnxruntime
import tensorrt


def sh(c):
    try:
        return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


print(json.dumps({
    "tensorrt": tensorrt.__version__, "onnxruntime": onnxruntime.__version__,
    "ort_providers": onnxruntime.get_available_providers(), "numpy": numpy.__version__, "onnx": onnx.__version__,
    "modelopt": sh("/opt/quant/bin/pip show nvidia-modelopt | grep ^Version | cut -d' ' -f2"),
    "modelopt_env_onnxruntime": sh("/opt/quant/bin/pip list 2>/dev/null | grep -i onnxruntime"),
    "modelopt_env_torch": sh("/opt/quant/bin/python -c 'import torch; print(torch.__version__)'"),
    "cuda": sh("echo $CUDA_VERSION"), "cudnn": sh("echo $CUDNN_VERSION"),
    "trtexec": sh("trtexec --help 2>&1 | grep -m1 -o 'TensorRT v[0-9]*'"),
    "python": sh("python3 --version"), "ubuntu": sh(". /etc/os-release; echo $VERSION_ID")}))
