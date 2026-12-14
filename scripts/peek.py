"""Quick look at measured rows (median of per-repeat p50s) without building the report."""
import glob
import json
from collections import defaultdict

lat, acc = defaultdict(list), {}
for f in glob.glob("results/raw/rows/*.json"):
    r = json.load(open(f))
    if r.get("scope") == "accuracy":
        acc[(r["model"], r["backend"], r["precision"], r.get("variant", ""), r.get("split", r.get("device", "")), r["metric"])] = r["metric_value"]
    elif r.get("p50_ms") is not None or r.get("min_ms") is not None:
        lat[(r["model"], r["backend"], r["precision"], r.get("variant", ""), r.get("batch"), r["scope"], r.get("device", "")[-12:])].append(
            (r.get("p50_ms") or 0, r.get("min_ms") or 0, r.get("sm_clock_end_mhz"), r.get("gpu_mem_mb")))
for k in sorted(lat, key=str):
    v = sorted(lat[k])
    p50s = [x[0] for x in v]
    print(f"{str(k):95s} p50 med={sorted(p50s)[len(p50s)//2]:8.3f} [{min(p50s):.3f}-{max(p50s):.3f}] min={min(x[1] for x in v):.3f} n={len(v)} clk={[x[2] for x in v]} mem={v[0][3]}")
for k in sorted(acc, key=str):
    print(f"{str(k):95s} {acc[k]*100:.2f}")
