#!/usr/bin/env bash
# Wait (max N seconds) for a running `docker build` to finish.
N=${1:-540}; t=0
while pgrep -f "docker build" >/dev/null && [ $t -lt $N ]; do sleep 10; t=$((t+10)); done
docker images | grep -E "edgebench|IMAGE"; df -h /mnt/c | tail -1
