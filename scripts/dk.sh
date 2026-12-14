#!/usr/bin/env bash
# Run a command inside a GPU container with the repo and data mounted.
# Usage: scripts/dk.sh [image] -- <command...>     (default image: edgebench:trt10)
IMG=edgebench:trt10
if [ "${2:-}" = "--" ]; then IMG=$1; shift 2; elif [ "${1:-}" = "--" ]; then shift; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TTY=""; [ -t 0 ] && TTY="-it"
YOLOX_SRC="${YOLOX_SRC:-$HOME/src/YOLOX}"
YM=""; [ -d "$YOLOX_SRC" ] && YM="-v $YOLOX_SRC:/src/YOLOX"
exec docker run --rm $TTY --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e PYTHONPATH=/workspace/edgebench -e EDGEBENCH_CLOCKS_LOCKED="${EDGEBENCH_CLOCKS_LOCKED:-no}" \
  -e TAG -e MODEL -e REPEATS -e INPUT \
  -v "$ROOT":/workspace/edgebench -v "$HOME/data":/data $YM -w /workspace/edgebench "$IMG" "$@"
