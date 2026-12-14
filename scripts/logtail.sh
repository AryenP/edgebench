#!/usr/bin/env bash
# logtail.sh <start-marker> [n]: chain.log from the last line matching the marker, noise removed.
cd "$(dirname "$0")/.."
L=results/raw/logs/chain.log
N=$(grep -n "$1" $L | tail -1 | cut -d: -f1)
tail -n +${N:-1} $L | grep -vE "^Loading|^creating|^index|^DONE|^Running|^Evaluate|^Accumul| Average |MISSING|^skip|^\s*$|notice" | cut -c1-230 | tail -${2:-60}
