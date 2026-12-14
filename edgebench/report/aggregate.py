"""Collect results/raw/rows/*.json into results/results.csv (single source of truth)."""
import json
from pathlib import Path

import pandas as pd

COLS = ["model", "backend", "backend_version", "precision", "variant", "batch", "scope", "device", "n_iters",
        "repeat", "p50_ms", "p90_ms", "p99_ms", "mean_ms", "std_ms", "min_ms", "throughput_ips", "gpu_mem_mb",
        "artifact_mb", "metric", "metric_value", "eval_n", "clocks_locked", "sm_clock_mhz", "job_id",
        "timestamp", "notes"]


def load():
    rows = [json.loads(p.read_text()) for p in sorted(Path("results/raw/rows").glob("*.json"))]
    df = pd.DataFrame(rows)
    extra = [c for c in df.columns if c not in COLS]
    for c in COLS:
        if c not in df.columns:
            df[c] = None
    return df[COLS + sorted(extra)]


def main():
    df = load()
    df.to_csv("results/results.csv", index=False)
    print(f"results/results.csv: {len(df)} rows")


if __name__ == "__main__":
    main()
