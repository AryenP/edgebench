#!/usr/bin/env bash
# wait_for.sh <path-or-pattern> [max_seconds]: block until the file exists (or timeout).
N=${2:-540}; t=0
while ! ls $1 >/dev/null 2>&1 && [ $t -lt $N ]; do sleep 5; t=$((t+5)); done
ls -la $1 2>&1 | cut -c25-
