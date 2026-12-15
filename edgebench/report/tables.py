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
            ("trt_python_graph", "TensorRT 10 (python, CUDA graph + spin-wait)"),
            ("trt_python", "TensorRT 10 (python, plain enqueue)"), ("trt11_trtexec", "TensorRT 11 (trtexec)"),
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
        acc_bk = "trt_python" if bk in ("trt_trtexec", "trt_python_graph") else bk  # same engine files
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

def stages(df, model, prec, var, scope):
    r = sel(df, model=model, backend="trt_python_graph", precision=prec, variant=var, scope=scope)
    if r.empty:
        return DASH
    return " / ".join(f"{r[c].median():.2f}" for c in ("s3_decode_p50_ms", "s3_pre_p50_ms", "s3_infer_p50_ms", "s3_post_p50_ms"))


def table6(df, model="yolox_s"):
    """Measurement scopes on the same engines (python harness, CUDA graph + spin-wait)."""
    out = ["| Precision | S1 compute (trtexec) | S1 compute (python, CUDA graph) | S1 (python, plain enqueue) | S2 = S1 + H2D/D2H (plain enqueue) | S3 end-to-end (CPU decode + NMS) | S3 stages: decode / preprocess / infer+copies / NMS | S3-gpu (nvJPEG decode, GPU letterbox + NMS) | S3-gpu stages | S3-hybrid (CPU decode, GPU letterbox + NMS) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for label, prec, var in (("FP32", "fp32", ""), ("FP16", "fp16", ""), ("INT8 entropy", "int8", "entropy"), ("INT8 head FP16", "int8", "headfp16")):
        s3 = sel(df, model=model, backend="trt_python_graph", precision=prec, variant=var, scope="S3")
        st = DASH
        if not s3.empty:
            st = " / ".join(f"{s3[c].median():.2f}" for c in ("s3_decode_p50_ms", "s3_pre_p50_ms", "s3_infer_p50_ms", "s3_post_p50_ms"))
        out.append(f"| {label} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | {f_lat(lat(df, model, 'trt_python_graph', prec, var))} | "
                   f"{f_lat(lat(df, model, 'trt_python', prec, var))} | {f_lat(lat(df, model, 'trt_python', prec, var, scope='S2'))} | "
                   f"{f_lat(lat(df, model, 'trt_python_graph', prec, var, scope='S3'))} | {st} | "
                   f"{f_lat(lat(df, model, 'trt_python_graph', prec, var, scope='S3-gpu'))} | {stages(df, model, prec, var, 'S3-gpu')} | "
                   f"{f_lat(lat(df, model, 'trt_python_graph', prec, var, scope='S3-hybrid'))} |")
    return "\n".join(out) + ("\n\nAll ms, batch 1, median of 3 per-process p50s (min–max). S3 = JPEG decode (from RAM) + letterbox + H2D + engine + D2H + "
                             "decode/NMS at conf 0.25, single host thread, 1,000 COCO images per process. S3-gpu keeps the image on the GPU from nvJPEG decode to "
                             "NMS (only the JPEG bytes go up and the kept boxes come back); S3-hybrid decodes on the CPU with OpenCV and does the rest on the GPU.")


def table7(df, model="lraspp_mnv3"):
    la = json.loads(Path("results/layer_analysis.json").read_text()) if Path("results/layer_analysis.json").exists() else {}
    out = ["| Variant | mIoU | mF1 | ΔmIoU vs FP32 | p50 ms (trtexec) | Reformat share of time | INT8 / FP16 / FP32 layers |", "|---|---|---|---|---|---|---|"]
    base = acc(df, model, "trt_python", "fp32", "", "mIoU")
    for label, prec, var in (("FP32 (reference)", "fp32", ""), ("FP16", "fp16", ""), ("INT8 entropy, full", "int8", "entropy"),
                             ("INT8 max, full", "int8", "max"), ("INT8, head FP16", "int8", "headfp16"),
                             ("INT8, squeeze-excite FP16", "int8", "sefp16"), ("INT8, SE + head FP16", "int8", "sehead"),
                             ("INT8, QAT weights, re-quantized (same Q/DQ placement as the rows above)", "int8", "qatw"),
                             ("INT8, QAT weights, re-quantized, squeeze-excite FP16", "int8", "qatw_sefp16"),
                             ("INT8, QAT graph as trained (Q/DQ at conv inputs, rest FP32)", "int8", "qat"),
                             ("INT8, QAT graph as trained, squeeze-excite unquantized", "int8", "qat_sefp")):
        a, f1 = acc(df, model, "trt_python", prec, var, "mIoU"), acc(df, model, "trt_python", prec, var, "mF1")
        L = la.get(f"{model}.{prec}{('_' + var) if var else ''}.b1", {})
        dt = L.get("dtype_counts", {})
        d = DASH if a is None or base is None or prec == "fp32" else f"{a - base:+.2f}"
        out.append(f"| {label} | {f_acc(a, 2)} | {f_acc(f1, 2)} | {d} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | "
                   f"{('%.1f%%' % L['reformat_time_pct']) if 'reformat_time_pct' in L else DASH} | "
                   + (f"{dt.get('Int8', 0)} / {dt.get('Half', 0)} / {dt.get('Float', 0)} |" if L else f"{DASH} |"))
    foot = ["QAT = 3 epochs of self-distillation from the FP32 model on VOC JPEGs outside the validation set (no labels used); "
            "validation mIoU was only used for reporting."]
    a0, a1 = acc(df, model, "ort_trt", "int8", "entropy", "mIoU"), acc(df, model, "ort_trt", "int8", "entropy_noopt", "mIoU")
    if a1 is not None:
        foot.append(f"ORT TensorRT EP on the INT8 entropy file: mIoU {f_acc(a0, 2)} with ORT defaults, {f_acc(a1, 2)} with ORT graph "
                    f"optimization disabled (S1 p50 {f_lat(lat(df, model, 'ort_trt', 'int8', 'entropy_noopt'))} ms); see Known issues.")
    return "\n".join(out) + "\n\n" + " ".join(foot)

def table0(df):
    """Headline: one row per step of the optimisation path."""
    base = lat(df, "yolox_s", "torch_eager", "fp32")
    out = ["| YOLOX-s, 640×640, batch 1 | p50 latency (ms) | vs PyTorch eager | COCO mAP50-95 |", "|---|---|---|---|"]
    rows = [("PyTorch eager FP32, RTX 4070", "torch_eager", "fp32", "", ("ort_cpu", "fp32", "")),
            ("TensorRT FP32", "trt_trtexec", "fp32", "", ("trt_python", "fp32", "")),
            ("TensorRT FP16", "trt_trtexec", "fp16", "", ("trt_python", "fp16", "")),
            ("TensorRT INT8 (Q/DQ, head FP16)", "trt_trtexec", "int8", "headfp16", ("trt_python", "int8", "headfp16")),
            ("TensorRT INT8 (Q/DQ, entropy)", "trt_trtexec", "int8", "entropy", ("trt_python", "int8", "entropy"))]
    for label, bk, prec, var, ak in rows:
        x = lat(df, "yolox_s", bk, prec, var)
        a = acc(df, "yolox_s", *ak, "mAP50-95", "eval")
        sp = DASH if not x or not base else f"{base['med'] / x['med']:.1f}×"
        out.append(f"| {label} | {f_lat(x)} | {sp} | {f_acc(a, 2)} |")
    hub = df[(df["backend"] == "aihub_tflite") & (df["scope"] == "on-device")]
    for label, model, dev, prec in (("Snapdragon 8 Elite NPU (Galaxy S25), w8a8, Focus→conv export", "yolox_s_focusconv", "S25", "w8a8"),
                                    ("Snapdragon 8 Elite NPU (Galaxy S25), w8a8, stock export", "yolox_s", "S25", "w8a8"),
                                    ("Snapdragon 8 Gen 1 NPU (Galaxy S22), w8a8, Focus→conv export", "yolox_s_focusconv", "S22", "w8a8")):
        g = hub[(hub["model"] == model) & hub["device"].str.contains(dev) & (hub["precision"] == prec)]
        if g.empty:
            continue
        m = g["min_ms"].dropna().to_numpy()
        accr = df[(df["backend"] == "aihub_tflite") & (df["scope"] == "accuracy") & (df["model"] == model) &
                  df["device"].astype(str).str.contains(dev) & (df["precision"] == prec)]
        a = DASH if accr.empty else f"{accr.iloc[-1]['metric_value'] * 100:.1f} on 200 images (FP32: {accr.iloc[-1].get('ref_value', float('nan')) * 100:.1f})"
        out.append(f"| {label} | {np.median(m):.2f} ({m.min():.2f}–{m.max():.2f}) min-of-runs | {DASH} | {a} |")
    return "\n".join(out) + ("\n\nGPU rows: scope S1 (model compute, tensors on device), median of 3 fresh-process p50s (min–max), mAP on 4,500 COCO val2017 images "
                             "not used for calibration. Phone rows: Qualcomm AI Hub's statistic (minimum over on-device runs), median over 3 jobs.")


def main():
    df = load()
    parts = ["# EdgeBench results (generated by `make report`; do not edit)\n",
             "## Table 0: headline\n", table0(df), "",
             "## Table 1: YOLOX-s, batch 1, RTX 4070\n", table1(df),
             "\n## Table 2: batch sweep, TensorRT 10 (trtexec), YOLOX-s\n", table2(df),
             "\n## Table 3: INT8 ablations, YOLOX-s, TensorRT 10, batch 1\n", table3(df),
             "\n## Table 4: Snapdragon via Qualcomm AI Hub\n", table4(df),
             "\n## Table 5: LRASPP-MobileNetV3-Large (fallback segmentation model), RTX 4070, batch 1, 520×520\n",
             table1(df, "lraspp_mnv3", ("mIoU", "mF1"), None, head=False),
             "\n## Table 6: measurement scopes, YOLOX-s, TensorRT 10, batch 1\n", table6(df),
             "\n## Table 7: INT8 ablations, LRASPP-MobileNetV3-Large, TensorRT 10, batch 1\n", table7(df)]
    Path("results/tables.md").write_text("\n".join(parts) + "\n")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
