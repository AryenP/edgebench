#!/usr/bin/env bash
# Environment capture -> results/env/env.json (run from WSL; calls into the bench container).
cd "$(dirname "$0")/.."
mkdir -p results/env
PS=/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/powershell.exe
WIN=$($PS -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).Caption + ' build ' + (Get-CimInstance Win32_OperatingSystem).BuildNumber" 2>/dev/null | tr -d '\r')
RAM=$($PS -NoProfile -Command "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)" 2>/dev/null | tr -d '\r')
WSLV=$(/mnt/c/WINDOWS/system32/wsl.exe --version 2>/dev/null | tr -d '\0\r' | head -1)
GPU=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,vbios_version,memory.total --format=csv,noheader)
CPU=$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')
DIGESTS=$(for i in edgebench:trt10 nvcr.io/nvidia/tensorrt:26.05-py3 nvcr.io/nvidia/tensorrt:26.11-py3 nvcr.io/nvidia/pytorch:26.11-py3; do
  d=$(docker image inspect --format '{{.Id}} {{.RepoDigests}}' $i 2>/dev/null) && echo "\"$i\": \"$d\","; done)
CONT=$(scripts/dk.sh -- python - <<'EOF' 2>/dev/null | tail -1
import json, subprocess, tensorrt, onnxruntime, numpy, onnx
def sh(c):
    try: return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return None
print(json.dumps({"tensorrt": tensorrt.__version__, "onnxruntime": onnxruntime.__version__,
  "ort_providers": onnxruntime.get_available_providers(), "numpy": numpy.__version__, "onnx": onnx.__version__,
  "modelopt": sh("/opt/quant/bin/pip show nvidia-modelopt | grep ^Version | cut -d' ' -f2"),
  "modelopt_env_onnxruntime": sh("/opt/quant/bin/pip list 2>/dev/null | grep -i onnxruntime"),
  "cuda": sh("echo $CUDA_VERSION"), "cudnn": sh("echo $CUDNN_VERSION"),
  "python": sh("python3 --version"), "ubuntu": sh(". /etc/os-release; echo $VERSION_ID")}))
EOF
)
source .venv-tools/bin/activate
TOOLS=$(python -c "import json,torch,onnx,onnxruntime,qai_hub,sys; print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,'onnx':onnx.__version__,'onnxruntime':onnxruntime.__version__,'qai_hub':qai_hub.__version__}))")
cat > results/env/env.json <<EOF
{
 "captured": "$(date -Iseconds)",
 "windows": "$WIN", "ram_gb": "$RAM", "wsl": "$WSLV", "wsl_kernel": "$(uname -r)",
 "wsl_distro": "$(lsb_release -ds)", "cpu": "$CPU", "physical_cores": $(lscpu -p=core | grep -v '#' | sort -u | wc -l),
 "wsl_memory_limit": "$(grep -E '^memory' /mnt/c/Users/*/.wslconfig 2>/dev/null | head -1)",
 "gpu_name_driver_vbios_mem": "$GPU",
 "images": { $DIGESTS "_": "" },
 "bench_container": ${CONT:-null},
 "tools_venv": $TOOLS,
 "clocks_locked": "no (nvidia-smi -lgc not attempted: needs an admin shell; runs are unlocked)"
}
EOF
python -m json.tool results/env/env.json > /dev/null && echo ENV_OK && cat results/env/env.json
