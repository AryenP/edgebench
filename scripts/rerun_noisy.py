"""F10 handling: drop the python-harness latency rows of any configuration whose three
per-process p50s spread by more than 10% of their median, so the next (idempotent)
bench pass re-measures it in a quiet window. Dropped rows are logged, not hidden."""
import glob
import json
import os
import time
from collections import defaultdict

groups = defaultdict(list)
for f in glob.glob("results/raw/rows/lat.*.json"):
    r = json.load(open(f))
    if r["backend"] in ("trt_trtexec", "trt11_trtexec"):
        continue
    key = (r["model"], r["backend"], r["precision"], r.get("variant", ""), r["batch"])
    groups[key].append((f, r["scope"], r["p50_ms"]))
log = []
for key, rows in groups.items():
    s1 = sorted(p for _, sc, p in rows if sc == "S1")
    if len(s1) < 2:
        continue
    med = s1[len(s1) // 2]
    if (s1[-1] - s1[0]) / med > 0.10:
        log.append({"config": key, "p50s": s1, "spread_pct": 100 * (s1[-1] - s1[0]) / med, "t": time.strftime("%H:%M:%S")})
        for f, _, _ in rows:
            os.remove(f)
os.makedirs("results/raw/logs", exist_ok=True)
with open("results/raw/logs/discarded_noisy_runs.jsonl", "a") as fh:
    for x in log:
        fh.write(json.dumps(x) + "\n")
print(f"{len(log)} noisy configurations dropped for re-measurement")
for x in log:
    print("  ", x["config"], [round(p, 3) for p in x["p50s"]], f"{x['spread_pct']:.0f}%")
