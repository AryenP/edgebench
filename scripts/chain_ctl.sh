#!/usr/bin/env bash
# chain_ctl.sh start|stop|status  -- control the background GPU chain.
cd "$(dirname "$0")/.."
case "${1:-status}" in
  stop)
    for p in $(pgrep -f "bash scripts/gpu_[c]hain.sh"); do kill $p; done
    docker ps -q | xargs -r docker kill > /dev/null
    find artifacts/engines_* -size 0 -delete 2>/dev/null
    echo stopped ;;
  start)
    pgrep -f "bash scripts/gpu_[c]hain.sh" > /dev/null && { echo "already running"; exit 0; }
    setsid nohup bash scripts/${2:-gpu_chain.sh} > /dev/null 2>&1 &
    echo started ;;
  status)
    pgrep -f "bash scripts/gpu_[c]hain" > /dev/null && echo "chain: running" || echo "chain: not running"
    docker ps --format "container: {{.Status}}"
    grep "###" results/raw/logs/chain.log | tail -${2:-6}
    ls results/raw/rows 2>/dev/null | wc -l ;;
esac
