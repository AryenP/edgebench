"""Print the stored paired-bootstrap results (results/raw/bootstrap.json) as one line per engine."""
import json

b = json.load(open("results/raw/bootstrap.json"))
for k, v in b.items():
    if "dAP" not in v:
        continue
    name = k.replace("dets_yolox_s.trt_python.", "").replace(".eval", "")
    print(f"{name:16s} AP {v['AP'] * 100:5.2f}   dAP vs FP32 {v['dAP'] * 100:+.2f}   95% CI [{v['dAP_ci95'][0] * 100:+.2f}, {v['dAP_ci95'][1] * 100:+.2f}]")
