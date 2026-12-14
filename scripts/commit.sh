#!/usr/bin/env bash
# commit.sh "<message>": stage everything not ignored, refuse secrets/data, commit, push if a remote exists.
cd "$(dirname "$0")/.."
git add -A
BAD=$(git diff --cached --name-only | grep -iE "token|qai_hub|client\.ini|\.env$|\.jpg$|\.png$.*val2017|\.pth$|\.onnx$|\.plan$|\.tflite$" | grep -v "results/plots" || true)
if [ -n "$BAD" ]; then echo "REFUSING: suspicious files staged:"; echo "$BAD"; exit 1; fi
if git diff --cached -U0 | grep -iE "api_token\s*=|ghp_[A-Za-z0-9]{20,}|nvapi-[A-Za-z0-9]{20,}" > /dev/null; then echo "REFUSING: token-like string staged"; exit 1; fi
git commit -q -m "$1" && git log --oneline | head -3
git remote | grep -q origin && git push -q origin main && echo pushed
du -sh .git | cut -f1
