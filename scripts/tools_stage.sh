#!/usr/bin/env bash
# Tools-venv stage: splits -> export -> gate G1 -> calib/eval caches. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-tools/bin/activate
export PYTHONPATH="$PWD"
mkdir -p results/env results/raw artifacts
python - <<'EOF'
import hashlib, json, pathlib
d = pathlib.Path.home() / "data/coco"
out = {}
for n in ("val2017.zip", "annotations_trainval2017.zip"):
    p = d / n
    if p.exists():
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        out[n] = {"sha256": h.hexdigest(), "bytes": p.stat().st_size,
                  "url": ("http://images.cocodataset.org/zips/" if n.startswith("val") else "http://images.cocodataset.org/annotations/") + n}
w = pathlib.Path("weights/yolox_s.pth")
out["yolox_s.pth"] = {"sha256": hashlib.sha256(w.read_bytes()).hexdigest(), "bytes": w.stat().st_size,
                      "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth"}
pathlib.Path("results/env/data.json").write_text(json.dumps(out, indent=2))
print("data.json written")
EOF
python -m edgebench.data.splits --ann ~/data/coco/annotations/instances_val2017.json
python -m edgebench.export.export_yolox 2>&1 | tail -6
python -m edgebench.export.gate_g1
python -m edgebench.export.make_calib
ls -la artifacts
echo TOOLS_STAGE_DONE
