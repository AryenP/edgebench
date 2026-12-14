#!/usr/bin/env bash
# COCO val2017 (images follow Flickr terms; annotations CC BY 4.0) + YOLOX-s weights (Apache-2.0).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="${DATA:-$HOME/data}/coco"
mkdir -p "$D" "$ROOT/weights"
cd "$D"
[ -f val2017.zip ] || curl -sSfL -O http://images.cocodataset.org/zips/val2017.zip
[ -f annotations_trainval2017.zip ] || curl -sSfL -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
[ -d val2017 ] || unzip -qn val2017.zip
[ -f annotations/instances_val2017.json ] || unzip -qn annotations_trainval2017.zip annotations/instances_val2017.json
test "$(ls val2017 | wc -l)" = 5000
cd "$ROOT/weights"
[ -f yolox_s.pth ] || curl -sSfL -O https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
echo DATA_OK
