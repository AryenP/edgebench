#!/usr/bin/env bash
cd "$(dirname "$0")/.."
for d in edgebench edgebench/data edgebench/export edgebench/runners edgebench/bench edgebench/eval edgebench/quant edgebench/report edgebench/hub; do
  mkdir -p "$d"; touch "$d/__init__.py"
done
chmod +x scripts/*.sh edgebench/bench/*.sh
find edgebench -name __init__.py | wc -l
