"""Generate the markdown result tables (results/tables.md) from results/results.csv.

Latency cell = median of the per-repeat p50s (min-max of the p50s). A repeat is discarded
when its end-of-run SM clock differs by more than 5% from the median across repeats.
Nothing is typed by hand: a cell with no measurement prints as "—".
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DASH = "—"
PUBLISHED = {("yolox_s", "S25", "float"): 3.86, ("yolox_s", "S25", "w8a8"): 1.17, ("yolox_s", "S22", "w8a8"): 2.75}


def load():
    df = pd.read_csv("results/results.csv", low_memory=False)
    for c in ("variant", "metric", "notes"):
        df[c] = df[c].fillna("")
    return df


def sel(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def valid_repeats(rows):
    if "sm_clock_end_mhz" in rows and rows["sm_clock_end_mhz"].notna().sum() >= 2:
        med = rows["sm_clock_end_mhz"].median()
        ok = (rows["sm_clock_end_mhz"] - med).abs() <= 0.05 * med
        return rows[ok | rows["sm_clock_end_mhz"].isna()], int((~ok & rows["sm_clock_end_mhz"].notna()).sum())
    return rows, 0


def lat(df, model, backend, precision, variant="", batch=1, scope="S1", col="p50_ms"):
    rows = sel(df, model=model, backend=backend, precision=precision, variant=variant, batch=batch, scope=scope)
    if rows.empty:
        return None
    rows, dropped = valid_repeats(rows)
    v = rows[col].dropna().to_numpy()
    if v.size == 0:
        return None
    return {"med": float(np.median(v)), "lo": float(v.min()), "hi": float(v.max()), "n": int(v.size), "dropped": dropped,
            "mem": rows["gpu_mem_mb"].median() if rows["gpu_mem_mb"].notna().any() else None,
            "rss": rows["rss_peak_mb"].median() if "rss_peak_mb" in rows and rows["rss_peak_mb"].notna().any() else None,
            "art": rows["artifact_mb"].median() if rows["artifact_mb"].notna().any() else None}


def f_lat(x, digits=2):
    if x is None:
        return DASH
    s = f"{x['med']:.{digits}f} ({x['lo']:.{digits}f}–{x['hi']:.{digits}f})"
    return s + ("*" * (1 if x["dropped"] else 0))


def acc(df, model, backend, precision, variant, metric, split=None):
    rows = sel(df, model=model, backend=backend, precision=precision, variant=variant, metric=metric, scope="accuracy")
    if split is not None and "split" in rows:
        rows = rows[rows["split"] == split]
    return None if rows.empty else float(rows["metric_value"].iloc[-1]) * 100


def f_acc(v, d=1):
    return DASH if v is None else f"{v:.{d}f}"


BACKENDS = [("torch_eager", "PyTorch eager"), ("trt_trtexec", "TensorRT 10 (trtexec)"),
            ("trt_python", "TensorRT 10 (python)"), ("trt11_trtexec", "TensorRT 11 (trtexec)"),
            ("ort_trt", "ORT TensorRT EP"), ("ort_cuda", "ORT CUDA EP"), ("ort_cpu", "ORT CPU EP")]


def variants_for(backend):
    if backend == "torch_eager":
        return {"fp32": ("fp32", ""), "fp16": ("fp16", "autocast"), "int8": None, "int8h": None}
    if backend == "ort_cpu":
        return {"fp32": ("fp32", ""), "fp16": None, "int8": ("int8", "ort"), "int8h": None}
    return {"fp32": ("fp32", ""), "fp16": ("fp16", ""), "int8": ("int8", "entropy"), "int8h": ("int8", "headfp16")}


def version(df, model, backend):
    r = sel(df, model=model, backend=backend)
    return "" if r.empty else str(r["backend_version"].dropna().iloc[0])


def table1(df, model="yolox_s", metric=("mAP50-95", "mAP50"), split="eval", head=True):
    out = []
    hdr = ["Backend", "FP32 (TF32)", "FP16", "INT8 (entropy)"] + (["INT8 (head FP16)"] if head else []) + \
          [f"{metric[0]} / {metric[1]}: FP32 → FP16 → INT8", "GPU mem MB (FP16)", "Artifact MB FP32 / FP16 / INT8"]
    out.append("| " + " | ".join(hdr) + " |")
    out.append("|" + "---|" * len(hdr))
    for bk, label in BACKENDS:
        if sel(df, model=model, backend=bk).empty:
            continue
        vs = variants_for(bk)
        cells, arts = [], []
        for k in ["fp32", "fp16", "int8"] + (["int8h"] if head else []):
            if vs[k] is None:
                cells.append("N/A")
                continue
            cells.append(f_lat(lat(df, model, bk, *vs[k])))
        acc_bk = "trt_python" if bk in ("trt_trtexec",) else bk
        a = []
        for k in ("fp32", "fp16", "int8"):
            if vs[k] is None or bk in ("torch_eager", "trt11_trtexec"):
                a.append(DASH if bk != "ort_cpu" or k != "fp16" else "N/A")
                continue
            v0, v1 = acc(df, model, acc_bk, *vs[k], metric[0], split), acc(df, model, acc_bk, *vs[k], metric[1], split)
            a.append(DASH if v0 is None else f"{v0:.1f} / {v1:.1f}")
        for k in ("fp32", "fp16", "int8"):
            x = lat(df, model, bk, *vs[k]) if vs[k] else None
            arts.append(DASH if not x or x["art"] is None else f"{x['art']:.1f}")
        m = lat(df, model, bk, *(vs["fp16"] or vs["fp32"]))
        mem = DASH
        if m:
            mem = f"{m['mem']:.0f}" if m["mem"] is not None and bk != "ort_cpu" else (f"RSS {m['rss']:.0f}" if m["rss"] else DASH)
        ver = version(df, model, bk)
        out.append("| " + " | ".join([f"{label} `{ver}`"] + cells + [" → ".join(a), mem, " / ".join(arts)]) + " |")
    notf = lat(df, model, "trt_trtexec", "fp32", "notf32")
    foot = []
    if notf:
        foot.append(f"TensorRT FP32 with `--noTF32` (true FP32, trtexec): {f_lat(notf)} ms.")
    foot.append("Latency = scope S1 (model compute, device-resident tensors), batch 1, ms: median of 3 per-process p50s "
                "(min–max of the p50s). `*` = a repeat was discarded for SM-clock drift > 5%.")
    return "\n".join(out) + "\n\n" + " ".join(foot)


def table2(df, model="yolox_s"):
    out = ["| Batch | FP16 img/s | INT8 img/s | INT8/FP16 speedup | FP16 p50 ms | INT8 p50 ms |", "|---|---|---|---|---|---|"]
    for b in (1, 8, 32):
        f, i = lat(df, model, "trt_trtexec", "fp16", "", b), lat(df, model, "trt_trtexec", "int8", "entropy", b)
        if not f or not i:
            out.append(f"| {b} | {DASH} | {DASH} | {DASH} | {f_lat(f)} | {f_lat(i)} |")
            continue
        out.append(f"| {b} | {b / f['med'] * 1e3:.0f} | {b / i['med'] * 1e3:.0f} | {f['med'] / i['med']:.2f}× | {f_lat(f)} | {f_lat(i)} |")
    return "\n".join(out)


def table3(df, model="yolox_s"):
    bs = json.loads(Path("results/raw/bootstrap.json").read_text()) if Path("results/raw/bootstrap.json").exists() else {}
    la = json.loads(Path("results/layer_analysis.json").read_text()) if Path("results/layer_analysis.json").exists() else {}
    out = ["| Variant | AP | ΔAP vs FP32 (95% CI) | p50 ms | # Reformat layers | Reformat share of time | INT8 / FP16 / FP32 layers |",
           "|---|---|---|---|---|---|---|"]
    for label, prec, var in (("FP32 (reference)", "fp32", ""), ("FP16", "fp16", ""), ("INT8 entropy, full", "int8", "entropy"),
                             ("INT8 max, full", "int8", "max"), ("INT8 entropy, head FP16", "int8", "headfp16")):
        a = acc(df, model, "trt_python", prec, var, "mAP50-95", "eval")
        key = f"dets_{model}.trt_python.{prec}{('.' + var) if var else ''}.eval"
        b = bs.get(key, {})
        d = f"{b['dAP'] * 100:+.2f} ({b['dAP_ci95'][0] * 100:+.2f}, {b['dAP_ci95'][1] * 100:+.2f})" if "dAP" in b else DASH
        L = la.get(f"{model}.{prec}{('_' + var) if var else ''}.b1", {})
        dt = L.get("dtype_counts", {})
        out.append(f"| {label} | {f_acc(a, 2)} | {d} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | "
                   f"{L.get('n_reformat', DASH)} | {('%.1f%%' % L['reformat_time_pct']) if 'reformat_time_pct' in L else DASH} | "
                   f"{dt.get('Int8', 0)} / {dt.get('Half', 0)} / {dt.get('Float', 0)} |" if L else
                   f"| {label} | {f_acc(a, 2)} | {d} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | {DASH} | {DASH} | {DASH} |")
    return "\n".join(out)


def table4(df):
    hub = df[df["backend"] == "aihub_tflite"]
    out = ["| Model | Device | Precision | Latency ms: min (spread over jobs); median | Peak mem MB | Layers NPU / GPU / CPU | On-device accuracy, n=200 (FP32 ONNX, same 200) | Qualcomm published ms |",
           "|---|---|---|---|---|---|---|---|"]
    if hub.empty:
        return "\n".join(out) + "\n| — | — | — | — | — | — | — | — |"
    for (model, dev, prec, cu), g in hub[hub["scope"] == "on-device"].groupby(["model", "device", "precision", "variant"], sort=False):
        dk = "S25" if "S25" in dev else "S22" if "S22" in dev else dev
        mins, p50 = g["min_ms"].dropna().to_numpy(), g["p50_ms"].dropna().to_numpy()
        accr = df[(df["backend"] == "aihub_tflite") & (df["scope"] == "accuracy") & (df["model"] == model) &
                  (df["device"] == dev) & (df["precision"] == prec)]
        a = DASH
        if not accr.empty:
            r = accr.iloc[-1]
            a = f"{r['metric']} {r['metric_value'] * 100:.1f} ({r.get('ref_value', float('nan')) * 100:.1f})"
        pub = PUBLISHED.get((model, dk, prec))
        out.append(f"| {model} | {dk} | {prec}{'' if cu == 'npu' else ' (' + cu + ')'} | {np.median(mins):.2f} ({mins.min():.2f}–{mins.max():.2f}); "
                   f"{(np.median(p50) if p50.size else float('nan')):.2f} | {g['peak_mem_mb'].median():.0f} | "
                   f"{int(g['layers_npu'].median())} / {int(g['layers_gpu'].median())} / {int(g['layers_cpu'].median())} | {a} | {pub if pub else DASH} |")
    return "\n".join(out) + ("\n\nAI Hub statistic: minimum over the on-device runs of one job (`estimated_inference_time`); "
                             "the spread is over 3 jobs; the median is the median of `all_inference_times`. Not comparable to a GPU p50 without that label.")


def main():
    df = load()
    parts = ["# EdgeBench results (generated by `make report`; do not edit)\n",
             "## Table 1: YOLOX-s, batch 1, RTX 4070\n", table1(df),
             "\n## Table 2: batch sweep, TensorRT 10 (trtexec), YOLOX-s\n", table2(df),
             "\n## Table 3: INT8 ablations, YOLOX-s, TensorRT 10, batch 1\n", table3(df),
             "\n## Table 4: Snapdragon via Qualcomm AI Hub\n", table4(df),
             "\n## Table 5: LRASPP-MobileNetV3-Large (fallback segmentation model), RTX 4070, batch 1, 520×520\n",
             table1(df, "lraspp_mnv3", ("mIoU", "mF1"), None, head=False)]
    Path("results/tables.md").write_text("\n".join(parts) + "\n")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
