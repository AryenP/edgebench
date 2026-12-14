#!/usr/bin/env bash
# EdgeBench tools venv setup (brief section 3.5). Run as the normal WSL user.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
mkdir -p ~/edgebench ~/data ~/src
cd ~/edgebench
[ -d .venv-tools ] || uv venv .venv-tools --python 3.11
source .venv-tools/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install onnx onnxsim onnxruntime "qai-hub==0.60.*" opencv-python-headless pycocotools loguru tabulate thop setuptools wheel
[ -d ~/src/YOLOX ] || git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX ~/src/YOLOX
cd ~/src/YOLOX
uv pip install -e . --no-deps --no-build-isolation && uv pip install tqdm ninja psutil tensorboard
python - <<'EOF'
import torch, onnx, onnxruntime, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "onnx", onnx.__version__, "ort", onnxruntime.__version__)
try:
    import yolox; print("yolox", yolox.__version__)
except Exception as e:
    print("yolox import failed:", e)
try:
    import qai_hub; print("qai_hub", qai_hub.__version__)
except Exception as e:
    print("qai_hub import failed:", e)
EOF
echo SETUP_TOOLS_DONE
