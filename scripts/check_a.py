"""Check A: ORT lists the TensorRT + CUDA EPs and a TRT-EP session really loads with
CPU fallback disabled. Writes results/env/check_a.json."""
import json
import subprocess

import numpy as np
import onnxruntime as ort
import tensorrt

res = {"onnxruntime": ort.__version__, "tensorrt": tensorrt.__version__, "providers": ort.get_available_providers()}
x = np.zeros((1, 3, 640, 640), np.float32)
for ep, name in (("trt", "TensorrtExecutionProvider"), ("cuda", "CUDAExecutionProvider")):
    try:
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        s = ort.InferenceSession("artifacts/yolox_s.fp32.onnx", so, providers=[name])
        out = s.run(None, {"images": x})[0]
        res[ep] = {"ok": True, "session_providers": s.get_providers(), "out_shape": list(out.shape)}
    except Exception as e:
        res[ep] = {"ok": False, "error": str(e)[:500]}
try:
    res["quant_env"] = subprocess.check_output(
        "/opt/quant/bin/pip list 2>/dev/null | grep -iE 'modelopt|onnxruntime|^torch |cupy|^onnx '", shell=True, text=True).split("\n")
except Exception as e:
    res["quant_env"] = str(e)
json.dump(res, open("results/env/check_a.json", "w"), indent=1)
print(json.dumps(res, indent=1))
