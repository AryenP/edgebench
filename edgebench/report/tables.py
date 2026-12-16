"""Generate the markdown result tables (results/tables.md) from results/results.csv.

Latency cell = median of the per-repeat p50s (min-max of the p50s). A repeat is discarded
when its end-of-run SM clock differs by more than 5% from the median across repeats.
Nothing is typed by hand: a cell with no measurement prints as "—".
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DASH = "—"
PUBLISHED = {
    ("yolox_s", "S25", "float"): 3.86,
    ("yolox_s", "S25", "w8a8"): 1.17,
    ("yolox_s", "S22", "w8a8"): 2.75,
}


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
        return rows[ok | rows["sm_clock_end_mhz"].isna()], int(
            (~ok & rows["sm_clock_end_mhz"].notna()).sum()
        )
    return rows, 0


def lat(df, model, backend, precision, variant="", batch=1, scope="S1", col="p50_ms"):
    rows = sel(
        df,
        model=model,
        backend=backend,
        precision=precision,
        variant=variant,
        batch=batch,
        scope=scope,
    )
    if rows.empty:
        return None
    rows, dropped = valid_repeats(rows)
    v = rows[col].dropna().to_numpy()
    if v.size == 0:
        return None
    return {
        "med": float(np.median(v)),
        "lo": float(v.min()),
        "hi": float(v.max()),
        "n": int(v.size),
        "dropped": dropped,
        "mem": rows["gpu_mem_mb"].median()
        if rows["gpu_mem_mb"].notna().any()
        else None,
        "rss": rows["rss_peak_mb"].median()
        if "rss_peak_mb" in rows and rows["rss_peak_mb"].notna().any()
        else None,
        "art": rows["artifact_mb"].median()
        if rows["artifact_mb"].notna().any()
        else None,
    }


def f_lat(x, digits=2):
    if x is None:
        return DASH
    s = f"{x['med']:.{digits}f} ({x['lo']:.{digits}f}–{x['hi']:.{digits}f})"
    return s + ("*" * (1 if x["dropped"] else 0))


def acc(df, model, backend, precision, variant, metric, split=None):
    rows = sel(
        df,
        model=model,
        backend=backend,
        precision=precision,
        variant=variant,
        metric=metric,
        scope="accuracy",
    )
    if split is not None and "split" in rows:
        rows = rows[rows["split"] == split]
    return None if rows.empty else float(rows["metric_value"].iloc[-1]) * 100


def f_acc(v, d=1):
    return DASH if v is None else f"{v:.{d}f}"


BACKENDS = [
    ("torch_eager", "PyTorch eager"),
    ("trt_trtexec", "TensorRT 10 (trtexec)"),
    ("trt_python_graph", "TensorRT 10 (python, CUDA graph + spin-wait)"),
    ("trt_python", "TensorRT 10 (python, plain enqueue)"),
    ("trt11_trtexec", "TensorRT 11 (trtexec)"),
    ("ort_trt", "ORT TensorRT EP"),
    ("ort_cuda", "ORT CUDA EP"),
    ("ort_cpu", "ORT CPU EP"),
]


def variants_for(backend):
    if backend == "torch_eager":
        return {
            "fp32": ("fp32", ""),
            "fp16": ("fp16", "autocast"),
            "int8": None,
            "int8h": None,
        }
    if backend == "ort_cpu":
        return {
            "fp32": ("fp32", ""),
            "fp16": None,
            "int8": ("int8", "ort"),
            "int8h": None,
        }
    return {
        "fp32": ("fp32", ""),
        "fp16": ("fp16", ""),
        "int8": ("int8", "entropy"),
        "int8h": ("int8", "headfp16"),
    }


def version(df, model, backend):
    r = sel(df, model=model, backend=backend)
    return "" if r.empty else str(r["backend_version"].dropna().iloc[0])


def table1(df, model="yolox_s", metric=("mAP50-95", "mAP50"), split="eval", head=True):
    out = []
    hdr = (
        ["Backend", "FP32 (TF32)", "FP16", "INT8 (entropy)"]
        + (["INT8 (head FP16)"] if head else [])
        + [
            f"{metric[0]} / {metric[1]}: FP32 → FP16 → INT8",
            "GPU mem MB (FP16)",
            "Artifact MB FP32 / FP16 / INT8",
        ]
    )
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
        acc_bk = (
            "trt_python" if bk in ("trt_trtexec", "trt_python_graph") else bk
        )  # same engine files
        a = []
        for k in ("fp32", "fp16", "int8"):
            if vs[k] is None or bk in ("torch_eager", "trt11_trtexec"):
                a.append(DASH if bk != "ort_cpu" or k != "fp16" else "N/A")
                continue
            v0, v1 = (
                acc(df, model, acc_bk, *vs[k], metric[0], split),
                acc(df, model, acc_bk, *vs[k], metric[1], split),
            )
            a.append(DASH if v0 is None else f"{v0:.1f} / {v1:.1f}")
        for k in ("fp32", "fp16", "int8"):
            x = lat(df, model, bk, *vs[k]) if vs[k] else None
            arts.append(DASH if not x or x["art"] is None else f"{x['art']:.1f}")
        m = lat(df, model, bk, *(vs["fp16"] or vs["fp32"]))
        mem = DASH
        if m:
            mem = (
                f"{m['mem']:.0f}"
                if m["mem"] is not None and bk != "ort_cpu"
                else (f"RSS {m['rss']:.0f}" if m["rss"] else DASH)
            )
        ver = version(df, model, bk)
        out.append(
            "| "
            + " | ".join(
                [f"{label} `{ver}`"] + cells + [" → ".join(a), mem, " / ".join(arts)]
            )
            + " |"
        )
    notf = lat(df, model, "trt_trtexec", "fp32", "notf32")
    foot = []
    if notf:
        foot.append(
            f"TensorRT FP32 with `--noTF32` (true FP32, trtexec): {f_lat(notf)} ms."
        )
    foot.append(
        "Latency = scope S1 (model compute, device-resident tensors), batch 1, ms: median of 3 per-process p50s "
        "(min–max of the p50s). `*` = a repeat was discarded for SM-clock drift > 5%."
    )
    return "\n".join(out) + "\n\n" + " ".join(foot)


def table2(df, model="yolox_s"):
    out = [
        "| Batch | FP16 img/s | INT8 img/s | INT8/FP16 speedup | FP16 p50 ms | INT8 p50 ms |",
        "|---|---|---|---|---|---|",
    ]
    for b in (1, 8, 32):
        f, i = (
            lat(df, model, "trt_trtexec", "fp16", "", b),
            lat(df, model, "trt_trtexec", "int8", "entropy", b),
        )
        if not f or not i:
            out.append(f"| {b} | {DASH} | {DASH} | {DASH} | {f_lat(f)} | {f_lat(i)} |")
            continue
        out.append(
            f"| {b} | {b / f['med'] * 1e3:.0f} | {b / i['med'] * 1e3:.0f} | {f['med'] / i['med']:.2f}× | {f_lat(f)} | {f_lat(i)} |"
        )
    return "\n".join(out)


def table3(df, model="yolox_s"):
    bs = (
        json.loads(Path("results/raw/bootstrap.json").read_text())
        if Path("results/raw/bootstrap.json").exists()
        else {}
    )
    la = (
        json.loads(Path("results/layer_analysis.json").read_text())
        if Path("results/layer_analysis.json").exists()
        else {}
    )
    out = [
        "| Variant | AP | ΔAP vs FP32 (95% CI) | p50 ms | # Reformat layers | Reformat share of time | INT8 / FP16 / FP32 layers |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, prec, var in (
        ("FP32 (reference)", "fp32", ""),
        ("FP16", "fp16", ""),
        ("INT8 entropy, full", "int8", "entropy"),
        ("INT8 max, full", "int8", "max"),
        ("INT8 entropy, head FP16", "int8", "headfp16"),
    ):
        a = acc(df, model, "trt_python", prec, var, "mAP50-95", "eval")
        key = f"dets_{model}.trt_python.{prec}{('.' + var) if var else ''}.eval"
        b = bs.get(key, {})
        d = (
            f"{b['dAP'] * 100:+.2f} ({b['dAP_ci95'][0] * 100:+.2f}, {b['dAP_ci95'][1] * 100:+.2f})"
            if "dAP" in b
            else DASH
        )
        L = la.get(f"{model}.{prec}{('_' + var) if var else ''}.b1", {})
        dt = L.get("dtype_counts", {})
        out.append(
            f"| {label} | {f_acc(a, 2)} | {d} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | "
            f"{L.get('n_reformat', DASH)} | {('%.1f%%' % L['reformat_time_pct']) if 'reformat_time_pct' in L else DASH} | "
            f"{dt.get('Int8', 0)} / {dt.get('Half', 0)} / {dt.get('Float', 0)} |"
            if L
            else f"| {label} | {f_acc(a, 2)} | {d} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | {DASH} | {DASH} | {DASH} |"
        )
    return "\n".join(out)


def table4(df):
    hub = df[df["backend"] == "aihub_tflite"]
    out = [
        "| Model | Device | Precision | Latency ms: min (spread over jobs); median | Peak mem MB | Layers NPU / GPU / CPU | On-device accuracy, n=200 (FP32 ONNX, same 200) | Qualcomm published ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if hub.empty:
        return "\n".join(out) + "\n| — | — | — | — | — | — | — | — |"
    for (model, dev, prec, cu), g in hub[hub["scope"] == "on-device"].groupby(
        ["model", "device", "precision", "variant"], sort=False
    ):
        dk = "S25" if "S25" in dev else "S22" if "S22" in dev else dev
        mins, p50 = g["min_ms"].dropna().to_numpy(), g["p50_ms"].dropna().to_numpy()
        accr = df[
            (df["backend"] == "aihub_tflite")
            & (df["scope"] == "accuracy")
            & (df["model"] == model)
            & (df["device"] == dev)
            & (df["precision"] == prec)
        ]
        a = DASH
        if not accr.empty:
            r = accr.iloc[-1]
            a = f"{r['metric']} {r['metric_value'] * 100:.1f} ({r.get('ref_value', float('nan')) * 100:.1f})"
        pub = PUBLISHED.get((model, dk, prec))
        out.append(
            f"| {model} | {dk} | {prec}{'' if cu == 'npu' else ' (' + cu + ')'} | {np.median(mins):.2f} ({mins.min():.2f}–{mins.max():.2f}); "
            f"{(np.median(p50) if p50.size else float('nan')):.2f} | {g['peak_mem_mb'].median():.0f} | "
            f"{int(g['layers_npu'].median())} / {int(g['layers_gpu'].median())} / {int(g['layers_cpu'].median())} | {a} | {pub if pub else DASH} |"
        )
    return "\n".join(out) + (
        "\n\nAI Hub statistic: minimum over the on-device runs of one job (`estimated_inference_time`); "
        "the spread is over 3 jobs; the median is the median of `all_inference_times`. Not comparable to a GPU p50 without that label."
    )


def stages(df, model, prec, var, scope):
    r = sel(
        df,
        model=model,
        backend="trt_python_graph",
        precision=prec,
        variant=var,
        scope=scope,
    )
    if r.empty:
        return DASH
    return " / ".join(
        f"{r[c].median():.2f}"
        for c in (
            "s3_decode_p50_ms",
            "s3_pre_p50_ms",
            "s3_infer_p50_ms",
            "s3_post_p50_ms",
        )
    )


def table6(df, model="yolox_s"):
    """Measurement scopes on the same engines (python harness, CUDA graph + spin-wait)."""
    out = [
        "| Precision | S1 compute (trtexec) | S1 compute (python, CUDA graph) | S1 (python, plain enqueue) | S2 = S1 + H2D/D2H (plain enqueue) | S3 end-to-end (CPU decode + NMS) | S3 stages: decode / preprocess / infer+copies / NMS | S3-gpu (nvJPEG decode, GPU letterbox + NMS) | S3-gpu stages | S3-hybrid (CPU decode, GPU letterbox + NMS) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, prec, var in (
        ("FP32", "fp32", ""),
        ("FP16", "fp16", ""),
        ("INT8 entropy", "int8", "entropy"),
        ("INT8 head FP16", "int8", "headfp16"),
    ):
        s3 = sel(
            df,
            model=model,
            backend="trt_python_graph",
            precision=prec,
            variant=var,
            scope="S3",
        )
        st = DASH
        if not s3.empty:
            st = " / ".join(
                f"{s3[c].median():.2f}"
                for c in (
                    "s3_decode_p50_ms",
                    "s3_pre_p50_ms",
                    "s3_infer_p50_ms",
                    "s3_post_p50_ms",
                )
            )
        out.append(
            f"| {label} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | {f_lat(lat(df, model, 'trt_python_graph', prec, var))} | "
            f"{f_lat(lat(df, model, 'trt_python', prec, var))} | {f_lat(lat(df, model, 'trt_python', prec, var, scope='S2'))} | "
            f"{f_lat(lat(df, model, 'trt_python_graph', prec, var, scope='S3'))} | {st} | "
            f"{f_lat(lat(df, model, 'trt_python_graph', prec, var, scope='S3-gpu'))} | {stages(df, model, prec, var, 'S3-gpu')} | "
            f"{f_lat(lat(df, model, 'trt_python_graph', prec, var, scope='S3-hybrid'))} |"
        )
    return "\n".join(out) + (
        "\n\nAll ms, batch 1, median of 3 per-process p50s (min–max). S3 = JPEG decode (from RAM) + letterbox + H2D + engine + D2H + "
        "decode/NMS at conf 0.25, single host thread, 1,000 COCO images per process. S3-gpu keeps the image on the GPU from nvJPEG decode to "
        "NMS (only the JPEG bytes go up and the kept boxes come back); S3-hybrid decodes on the CPU with OpenCV and does the rest on the GPU."
    )


def table7(df, model="lraspp_mnv3"):
    la = (
        json.loads(Path("results/layer_analysis.json").read_text())
        if Path("results/layer_analysis.json").exists()
        else {}
    )
    out = [
        "| Variant | mIoU | mF1 | ΔmIoU vs FP32 | p50 ms (trtexec) | Reformat share of time | INT8 / FP16 / FP32 layers |",
        "|---|---|---|---|---|---|---|",
    ]
    base = acc(df, model, "trt_python", "fp32", "", "mIoU")
    for label, prec, var in (
        ("FP32 (reference)", "fp32", ""),
        ("FP16", "fp16", ""),
        ("INT8 entropy, full", "int8", "entropy"),
        ("INT8 max, full", "int8", "max"),
        ("INT8, head FP16", "int8", "headfp16"),
        ("INT8, squeeze-excite FP16", "int8", "sefp16"),
        ("INT8, SE + head FP16", "int8", "sehead"),
        (
            "INT8, QAT weights, re-quantized (same Q/DQ placement as the rows above)",
            "int8",
            "qatw",
        ),
        ("INT8, QAT weights, re-quantized, squeeze-excite FP16", "int8", "qatw_sefp16"),
        ("INT8, QAT graph as trained (Q/DQ at conv inputs, rest FP32)", "int8", "qat"),
        ("INT8, QAT graph as trained, squeeze-excite unquantized", "int8", "qat_sefp"),
    ):
        a, f1 = (
            acc(df, model, "trt_python", prec, var, "mIoU"),
            acc(df, model, "trt_python", prec, var, "mF1"),
        )
        L = la.get(f"{model}.{prec}{('_' + var) if var else ''}.b1", {})
        dt = L.get("dtype_counts", {})
        d = DASH if a is None or base is None or prec == "fp32" else f"{a - base:+.2f}"
        out.append(
            f"| {label} | {f_acc(a, 2)} | {f_acc(f1, 2)} | {d} | {f_lat(lat(df, model, 'trt_trtexec', prec, var))} | "
            f"{('%.1f%%' % L['reformat_time_pct']) if 'reformat_time_pct' in L else DASH} | "
            + (
                f"{dt.get('Int8', 0)} / {dt.get('Half', 0)} / {dt.get('Float', 0)} |"
                if L
                else f"{DASH} |"
            )
        )
    foot = [
        "QAT = 3 epochs of self-distillation from the FP32 model on VOC JPEGs outside the validation set (no labels used); "
        "validation mIoU was only used for reporting."
    ]
    a0, a1 = (
        acc(df, model, "ort_trt", "int8", "entropy", "mIoU"),
        acc(df, model, "ort_trt", "int8", "entropy_noopt", "mIoU"),
    )
    if a1 is not None:
        foot.append(
            f"ORT TensorRT EP on the INT8 entropy file: mIoU {f_acc(a0, 2)} with ORT defaults, {f_acc(a1, 2)} with ORT graph "
            f"optimization disabled (S1 p50 {f_lat(lat(df, model, 'ort_trt', 'int8', 'entropy_noopt'))} ms); see Known issues."
        )
    return "\n".join(out) + "\n\n" + " ".join(foot)


QC_MODELS = {
    "resnet_2plus1d": "ResNet-(2+1)D",
    "resnet_mixed": "ResNet-Mixed",
    "resnet_3d": "ResNet-3D",
}
QC_RUNTIMES = {
    "TFLITE": "TFLite",
    "QNN_DLC": "QNN DLC",
    "ONNX": "ONNX",
    "tflite": "TFLite",
    "qnn_dlc": "QNN DLC",
}
QC_DEVICES = {"S25": "Galaxy S25", "S24": "Galaxy S24", "S23": "Galaxy S23"}
QC_FOOT = (
    "AI Hub statistic: minimum over the on-device runs of one profile job; median of 3 jobs (min–max), ms. "
    "Job IDs are in the linked JSON."
)


def _load_raw(name):
    p = Path("results/raw") / name
    return json.loads(p.read_text()) if p.exists() else None


def _qc_cell(runs, value=lambda r: r["min_ms"], **match):
    v = sorted(
        value(r)
        for r in runs
        if "min_ms" in r and all(r.get(k) == x for k, x in match.items())
    )
    return (
        {"med": float(np.median(v)), "lo": v[0], "hi": v[-1], "dropped": 0}
        if len(v) >= 3
        else None
    )


def _change(a, b):
    """Stock time a, changed time b: '22× faster', '8.9% faster', '3.0% slower' or '2.74× slower'."""
    if a is None or b is None:
        return DASH
    r = a["med"] / b["med"]
    if r >= 10:
        return f"{r:.0f}× faster"
    if r >= 1.5:
        return f"{r:.1f}× faster"
    if r >= 1:
        return f"{(1 - 1 / r) * 100:.1f}% faster"
    return f"{(1 / r - 1) * 100:.1f}% slower" if 1 / r < 1.5 else f"{1 / r:.2f}× slower"


QC_VIDEO_CELLS = [
    ("float", "TFLITE", "S25"),
    ("float", "TFLITE", "S24"),
    ("float", "TFLITE", "S23"),
    ("w8a8", "TFLITE", "S25"),
    ("w8a8", "TFLITE", "S24"),
    ("w8a8", "TFLITE", "S23"),
    ("float", "QNN_DLC", "S25"),
    ("w8a8", "QNN_DLC", "S25"),
    ("float", "ONNX", "S25"),
    ("w8a8", "ONNX", "S25"),
]


def _video_accuracy():
    """Kinetics-400 top-1 / top-5 of the compiled w8a8 TFLite video classifiers, stock vs rewritten."""
    acc = _load_raw("qc_video_accuracy.json")
    if not acc:
        return ""
    kq = _load_raw("qc_video_kinetics_quant.json") or {}
    n_calib = len(kq.get("calibration_videos") or [])
    calibrations = {
        "kinetics": f"Kinetics-400, {n_calib} views",
        "bundled": "bundled video, 8 clips",
    }
    rows, counts = [], set()
    for m, label in QC_MODELS.items():
        for c, c_label in calibrations.items():
            v = acc["models"].get(m, {}).get(c, {})
            if {"stock", "conv2d"} <= v.keys() and "torch_fp32" in v["stock"]:
                cells = (
                    v["stock"]["torch_fp32"],
                    v["stock"]["device"],
                    v["conv2d"]["device"],
                )
                counts |= {(r["samples"], r["videos"]) for r in cells}
                rows.append(
                    f"| {label} | {c_label} | "
                    + " | ".join(f"{r['top1']:.1f} / {r['top5']:.1f}" for r in cells)
                    + " |"
                )
    if not rows:
        return ""
    if len(counts) != 1:
        raise ValueError(f"accuracy runs differ in sample count: {counts}")
    views, videos = counts.pop()
    return (
        f"\n\nKinetics-400 accuracy, top-1 / top-5 % on {videos} videos of validation part 0 ({views} views), "
        "w8a8 TFLite on Galaxy S25, from qai_hub_models' own `qai-hub-models evaluate --hub-model-id` on the "
        "compiled models ([`qc_video_accuracy.json`](results/raw/qc_video_accuracy.json)):\n\n"
        "| Model | w8a8 calibration | fp32 PyTorch | Stock | Conv3d as Conv2d |\n"
        "|---|---|---|---|---|\n"
        + "\n".join(rows)
        + "\n\nThe 8-clip models are the w8a8 rows of the table above. The Kinetics-400 calibration uses one "
        f"view from each of {n_calib} videos that are not among the evaluated ones "
        "([`qc_video_kinetics_quant.py`](edgebench/hub/qc_video_kinetics_quant.py), "
        "[`qc_video_kinetics_quant.json`](results/raw/qc_video_kinetics_quant.json))."
    )


def _accuracy_sentence():
    """How far the rewritten w8a8 models' Kinetics-400 accuracy is from stock, in one sentence."""
    models = (_load_raw("qc_video_accuracy.json") or {}).get("models") or {}
    pairs = [
        (v["stock"]["device"], v["conv2d"]["device"])
        for m in QC_MODELS
        for v in (models.get(m) or {}).values()
        if {"stock", "conv2d"} <= v.keys()
    ]
    if not pairs:
        return ""
    d1 = max(abs(a["top1"] - b["top1"]) for a, b in pairs)
    d5 = max(abs(a["top5"] - b["top5"]) for a, b in pairs)
    videos = "/".join(str(n) for n in sorted({r["videos"] for p in pairs for r in p}))
    return (
        f" On Kinetics-400 ({videos} videos), the rewritten w8a8 models' top-1 and top-5 are within "
        f"{d1:.0f} and {d5:.0f} points of the stock models'."
    )


def table8():
    """qai_hub_models video classifiers: stock vs every Conv3d run as a Conv2d on (T, C, H, W)."""
    d = _load_raw("qc_video_matrix.json")
    if d is None:
        return "_not run_"
    out = [
        "| Model | Precision | Runtime | Device | Stock | Conv3d as Conv2d | Change |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, label in QC_MODELS.items():
        for prec, rt, dev in QC_VIDEO_CELLS:
            a = _qc_cell(
                d["runs"],
                model=m,
                variant="stock",
                precision=prec,
                runtime=rt,
                device=dev,
            )
            b = _qc_cell(
                d["runs"],
                model=m,
                variant="conv2d",
                precision=prec,
                runtime=rt,
                device=dev,
            )
            out.append(
                f"| {label} | {prec} | {QC_RUNTIMES[rt]} | {QC_DEVICES[dev]} | {f_lat(a)} | {f_lat(b)} | {_change(a, b)} |"
            )
    ondev = []
    for dev, res in (
        (_load_raw("qc_video_ondevice.json") or {}).get("results") or {}
    ).items():
        if len(res) == len(QC_MODELS):
            top1 = all(v["top1_same_device"] for v in res.values())
            flips = [
                (QC_MODELS[m], c)
                for m, v in res.items()
                for c in v.get("top5_mismatch_clips", [])
            ]
            worst = max(
                v["max_abs_diff_device_stock_vs_rewritten"] for v in res.values()
            )
            top5 = (
                "same top-5"
                if not flips
                else "same top-5 except "
                + ", ".join(
                    f"rank 5 of one {name} clip, where the float32 reference has ranks 5 and 6 "
                    f"{c['reference_gap_rank5_rank6']:.0e} apart"
                    for name, c in flips
                )
            )
            ondev.append(
                f"{QC_DEVICES[dev]}: {'same' if top1 else 'DIFFERENT'} top-1 on every clip, {top5}, largest probability "
                f"difference {worst:.2g}"
            )
    check = (
        (
            " On-device outputs of stock vs rewritten (float TFLite, 3 clips of the bundled video; "
            "[`qc_video_ondevice.json`](results/raw/qc_video_ondevice.json)): "
            + "; ".join(ondev)
            + "."
        )
        if ondev
        else ""
    )
    return "\n".join(out) + (
        "\n\nEach model exported with its own qai_hub_models 0.68.0 recipe; the rewritten variant wraps the network in "
        "`VideoResNetAs2d` ([`conv3d_as_conv2d.py`](edgebench/hub/conv3d_as_conv2d.py)), same weights."
        + check
        + " "
        + QC_FOOT
        + " [`qc_video_matrix.json`](results/raw/qc_video_matrix.json)"
        + _video_accuracy()
    )


def table9():
    """One PAD / ADD on the same number of elements as a rank-5 or a rank-4 tensor."""
    d = _load_raw("qc_rank5_ops.json")
    if d is None:
        return "_not run_"
    runs = d["runs"]
    layouts = {
        "5d": "5-D (1, 64, 16, 56, 56)",
        "4d": "4-D, D in N (16, 64, 56, 56)",
        "4c": "4-D, D in C (1, 1024, 56, 56)",
    }
    kinds = {
        "tflite": "TFLite",
        "tflite_npu": "TFLite, `--compute_unit npu`",
        "tflite_cpu": "TFLite, `--compute_unit cpu`",
        "qnn_dlc": "QNN DLC",
    }
    out = [
        "| Op | Layout | Device | Runtime | Op layer (ran on) | Whole model |",
        "|---|---|---|---|---|---|",
    ]
    devices = [k for k in QC_DEVICES if k in d["devices"]]
    for cellname in ("pad5d", "pad4d", "pad4c", "add5d", "add4d"):
        for dev in devices:
            for kind, label in kinds.items():
                rows = [
                    r
                    for r in runs
                    if (r["cell"], r["runtime"], r["device"]) == (cellname, kind, dev)
                ]
                if not rows:
                    continue
                op = cellname[:3].upper()
                if all(r["status"] == "FAILED" for r in rows):
                    code = re.search(
                        r"QNN_[A-Z_]+|[A-Z][A-Z_]{6,}", rows[0].get("message", "")
                    )
                    layer, whole = (
                        DASH,
                        "failed: "
                        + (
                            f"`{code.group(0)}`"
                            if code
                            else rows[0].get("message", "")[:60]
                        ),
                    )
                else:
                    x = _qc_cell(
                        rows,
                        value=lambda r, o=op: max(
                            (t for typ, _, t in r["layers"] if typ == o),
                            default=float("nan"),
                        ),
                    )
                    units = sorted(
                        {
                            u
                            for r in rows
                            if "layers" in r
                            for typ, u, _ in r["layers"]
                            if typ == op
                        }
                    )
                    layer = (
                        f"{f_lat(x, 3)} ({'/'.join(units)})" if x and units else DASH
                    )
                    whole = f_lat(_qc_cell(rows), 3)
                out.append(
                    f"| {op} | {layouts[cellname[3:]]} | {QC_DEVICES[dev]} | {label} | {layer} | {whole} |"
                )
    return "\n".join(out) + (
        "\n\nSame number of elements in every layout. Channel-last input and output, so the compiled graph is the op "
        "alone ([`qc_rank5_ops.py`](edgebench/hub/qc_rank5_ops.py)). QNN DLC profiles give no per-op time here, "
        "so only the whole model is shown. "
        + QC_FOOT
        + " [`qc_rank5_ops.json`](results/raw/qc_rank5_ops.json)"
    )


def table10():
    """Focus stem vs equivalent 2x2 stride-2 conv, with qai_hub_models' own YOLOX recipe (TFLite)."""
    d = _load_raw("qc_focus_matrix.json")
    if d is None:
        return "_not run_"
    sm = d["summary_min_ms"]
    out = [
        "| Model | Precision | Device | Stock Focus | Focus as conv | Change |",
        "|---|---|---|---|---|---|",
    ]
    for m in ("yolox_s", "yolox_m"):
        for prec in ("float", "w8a8"):
            for dev in ("S25", "S24", "S23"):
                a, b = (sm.get(f"{m}.{v}.{prec}.{dev}") for v in ("stock", "focusconv"))
                a, b = (
                    {
                        "med": x["median_of_runs"],
                        "lo": x["min"],
                        "hi": x["max"],
                        "dropped": 0,
                    }
                    if x
                    else None
                    for x in (a, b)
                )
                out.append(
                    f"| {m} | {prec} | {QC_DEVICES[dev]} | {f_lat(a)} | {f_lat(b)} | {_change(a, b)} |"
                )
    return "\n".join(out) + (
        "\n\nTFLite, channel-last input, as in `Model.get_hub_compile_options`. "
        + QC_FOOT
        + " [`qc_focus_matrix.json`](results/raw/qc_focus_matrix.json); reported as "
        "[qualcomm/ai-hub-models#386](https://github.com/qualcomm/ai-hub-models/issues/386)."
    )


def table11():
    """MobileSAM image encoder: stock TinyViT vs the `patch_tinyvit` options and the package's own MLP patch."""
    d = _load_raw("qc_mobilesam.json")
    if d is None:
        return "_not run_"
    pub = d.get("published_ms", {})
    devices = {
        "S25": "Galaxy S25 (Family)",
        "S25-base": "Galaxy S25",
        "S24": "Galaxy S24",
        "S23": "Galaxy S23",
        "S22": "Galaxy S22",
    }
    variants = ("stock", "rank4", "c2dlinear", "mlpmap")
    out = [
        "| Device | Runtime | Published (perf.yaml) | Stock | Windows in rank 4 | `Conv2DInplaceLinear` on the MLP "
        "| MLP on the map | MLP on the map vs stock |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dev, dlabel in devices.items():
        for rt in ("TFLITE", "QNN_DLC", "ONNX"):
            if not any(r["runtime"] == rt and r["device"] == dev for r in d["runs"]):
                continue
            cells = {v: _qc_cell(d["runs"], variant=v, runtime=rt, device=dev) for v in variants}
            p_ms = pub.get(dev.removesuffix("-base"), {}).get(rt)
            out.append(
                f"| {dlabel} | {QC_RUNTIMES[rt]} | {p_ms if p_ms is not None else DASH} | "
                + " | ".join(f_lat(cells[v]) for v in variants)
                + f" | {_change(cells['stock'], cells['mlpmap'])} |"
            )
    state = d.get("state", {})
    eq = state.get("mlpmap", {}).get("max_abs_diff_vs_stock")
    c2d_eq = state.get("c2dlinear", {}).get("max_abs_diff_vs_stock")
    ondev = "; ".join(
        f"{QC_RUNTIMES[k.split('.')[0]]} on {devices[k.split('.')[1]]}: largest difference between the image embeddings "
        f"{v['max_abs_diff_stock_vs_mlpmap']:.2g}, cosine similarity to float32 PyTorch {v['cosine_vs_float32_pytorch']['stock']:.5f} "
        f"(stock) and {v['cosine_vs_float32_pytorch']['mlpmap']:.5f} (MLP on the map)"
        for k, v in d.get("outputs", {}).items()
    )
    notes = [
        "Float, 1024×1024 input, qai_hub_models 0.68.0 recipe.",
        "`Conv2DInplaceLinear` is the package's own Linear-to-1x1-Conv2d patch, which it applies to the MobileSAM decoder, "
        "here applied to the TinyViT MLPs" + (f" (PyTorch output within {c2d_eq:.0e} of stock)." if c2d_eq is not None else "."),
        "The other variants apply [`patch_tinyvit`](edgebench/hub/tinyvit_rank4.py)"
        + (f"; PyTorch output differs from stock by at most {eq}." if eq is not None else "."),
    ]
    if ondev:
        notes.append(f"On-device, bundled image, stock vs MLP on the map: {ondev}.")
    notes.append(QC_FOOT + " [`qc_mobilesam.json`](results/raw/qc_mobilesam.json)")
    return "\n".join(out) + "\n\n" + " ".join(notes)


def qc_finding():
    """'What it found' item for the qai_hub_models work, built from the same JSON files as Tables 8 and 10."""
    d, audit, focus, qnn = (
        _load_raw(n)
        for n in (
            "qc_video_matrix.json",
            "qc_video_matrix_r2p1d_stock_tflite_s25_pads.json",
            "qc_focus_matrix.json",
            "qc_video_matrix_r2p1d_stock_qnn_s25_profile.json",
        )
    )
    if d is None or audit is None:
        return ""

    def speedups(prec, rt, devs):
        out = []
        for m in QC_MODELS:
            for dev in devs:
                a = _qc_cell(
                    d["runs"],
                    model=m,
                    variant="stock",
                    precision=prec,
                    runtime=rt,
                    device=dev,
                )
                b = _qc_cell(
                    d["runs"],
                    model=m,
                    variant="conv2d",
                    precision=prec,
                    runtime=rt,
                    device=dev,
                )
                if a and b:
                    out.append(a["med"] / b["med"])
        return out

    fl, q8 = (
        speedups("float", "TFLITE", ["S25", "S24", "S23"]),
        speedups("w8a8", "TFLITE", ["S25", "S24", "S23"]),
    )
    if not fl:
        return ""
    ops = audit["ops_by_type_and_rank"]
    rank5 = sum(v for k, v in ops.items() if k.endswith("@5"))
    ns = [x["ns_per_output_element"] for x in audit["pads"]]
    w8 = (
        f", and {min(q8):.0f}–{max(q8):.0f}× faster in w8a8 on the same phones" if q8 else ""
    )
    text = (
        "7. **Qualcomm's video classifiers run an order of magnitude faster on TFLite after an exact rewrite.** "
        f"In qai_hub_models' ResNet-(2+1)D compiled for TFLite, {rank5} of {sum(ops.values())} ops run on rank-5 tensors, "
        f"and each rank-5 `PAD` costs {min(ns):.0f}–{max(ns):.0f} ns per output element "
        "([audit](results/raw/qc_video_matrix_r2p1d_stock_tflite_s25_pads.json))"
        + (
            f"; the QNN DLC build of the same model folds that padding into its convolutions and has no `PAD` among its "
            f"{len(qnn['execution_detail'])} layers"
            if qnn
            and not any(
                "pad" in x.get("name", "").lower() for x in qnn["execution_detail"]
            )
            else ""
        )
        + ". Running each `Conv3d` as one `Conv2d` "
        "over neighbouring frames stacked on channels (same weights, same outputs) makes TFLite "
        f"{min(fl):.0f}–{max(fl):.0f}× faster in float on Galaxy S25 / S24 / S23{w8} (Table 8).{_accuracy_sentence()} QNN DLC gets slower "
        "with the rewritten graph, so it is a TFLite-only change."
    )
    if focus:
        gains = [
            (
                1
                - focus["summary_min_ms"][k.replace(".stock.", ".focusconv.")][
                    "median_of_runs"
                ]
                / v["median_of_runs"]
            )
            * 100
            for k, v in focus["summary_min_ms"].items()
            if ".stock." in k
        ]
        text += (
            f" The same check on Qualcomm's YOLOX recipe found a smaller {min(gains):.1f}–{max(gains):.1f}% gain from "
            "running the Focus stem as a conv (Table 10)."
        )
    return text + mobilesam_finding()


def mobilesam_finding():
    """Item 8 of 'What it found', from qc_mobilesam.json and the two Galaxy S25 TFLite profiles."""
    d = _load_raw("qc_mobilesam.json")
    profiles = {
        v: _load_raw(f"qc_mobilesam_{v}_tflite_s25_profile.json")
        for v in ("stock", "mlpmap")
    }
    if d is None or None in profiles.values():
        return ""

    def ratio(rt, dev):
        a = _qc_cell(d["runs"], variant="stock", runtime=rt, device=dev)
        b = _qc_cell(d["runs"], variant="mlpmap", runtime=rt, device=dev)
        return a["med"] / b["med"] if a and b else None

    tfl = {dev: ratio("TFLITE", dev) for dev in ("S25", "S24", "S23", "S22")}
    qnn = {dev: ratio("QNN_DLC", dev) for dev in ("S25", "S24", "S23", "S22")}
    if None in tfl.values() or None in qnn.values():
        return ""

    def ms(v, kind):
        return (
            sum(
                x["execution_time"]
                for x in profiles[v]["execution_detail"]
                if x["type"] == kind
            )
            / 1000
        )

    total = (
        sum(x["execution_time"] for x in profiles["stock"]["execution_detail"]) / 1000
    )
    hot = ms("stock", "RESHAPE") + ms("stock", "FULLY_CONNECTED")
    newer = [tfl[k] for k in ("S25", "S24", "S23")]
    s22_stock = _qc_cell(d["runs"], variant="stock", runtime="TFLITE", device="S22")[
        "med"
    ]
    s25_stock = _qc_cell(d["runs"], variant="stock", runtime="TFLITE", device="S25")[
        "med"
    ]
    qnn_txt = (
        "faster on QNN DLC on all four" if min(qnn.values()) > 1 else "mixed on QNN DLC"
    )
    return (
        f"\n8. **Qualcomm's Segment Anything encoder runs {min(newer):.0f}–{max(newer):.0f}× faster on TFLite on Galaxy S23–S25 after an "
        "exact rewrite.** In qai_hub_models' MobileSAM encoder on TFLite (Galaxy S25), RESHAPE and FULLY_CONNECTED layers take "
        f"{hot:.0f} of {total:.0f} ms of layer time: two reshapes that flatten a depthwise conv output, and MLP Linear layers fed "
        "rank-3 input. Running each TinyViT block's MLP on the (B, H, W, C) map and flattening after it (same outputs) makes TFLite "
        f"{tfl['S25']:.1f}× faster on Galaxy S25, {tfl['S24']:.1f}× on S24 and {tfl['S23']:.1f}× on S23. On Galaxy S22, whose stock "
        f"TFLite run is already {s25_stock / s22_stock:.1f}× faster than the S25's, the gain is {(1 - 1 / tfl['S22']) * 100:.0f}%. "
        f"The same graph is {qnn_txt} devices: {', '.join(f'{(1 - 1 / v) * 100:.0f}%' for v in qnn.values())} less time "
        "(S25, S24, S23, S22; Table 11)."
    )


def table0(df):
    """Headline: one row per step of the optimisation path."""
    base = lat(df, "yolox_s", "torch_eager", "fp32")
    out = [
        "| YOLOX-s, 640×640, batch 1 | p50 latency (ms) | vs PyTorch eager | COCO mAP50-95 |",
        "|---|---|---|---|",
    ]
    rows = [
        (
            "PyTorch eager FP32, RTX 4070",
            "torch_eager",
            "fp32",
            "",
            ("ort_cpu", "fp32", ""),
        ),
        ("TensorRT FP32", "trt_trtexec", "fp32", "", ("trt_python", "fp32", "")),
        ("TensorRT FP16", "trt_trtexec", "fp16", "", ("trt_python", "fp16", "")),
        (
            "TensorRT INT8 (Q/DQ, head FP16)",
            "trt_trtexec",
            "int8",
            "headfp16",
            ("trt_python", "int8", "headfp16"),
        ),
        (
            "TensorRT INT8 (Q/DQ, entropy)",
            "trt_trtexec",
            "int8",
            "entropy",
            ("trt_python", "int8", "entropy"),
        ),
    ]
    for label, bk, prec, var, ak in rows:
        x = lat(df, "yolox_s", bk, prec, var)
        a = acc(df, "yolox_s", *ak, "mAP50-95", "eval")
        sp = DASH if not x or not base else f"{base['med'] / x['med']:.1f}×"
        out.append(f"| {label} | {f_lat(x)} | {sp} | {f_acc(a, 2)} |")
    hub = df[(df["backend"] == "aihub_tflite") & (df["scope"] == "on-device")]
    for label, model, dev, prec in (
        (
            "Snapdragon 8 Elite NPU (Galaxy S25), w8a8, Focus→conv export",
            "yolox_s_focusconv",
            "S25",
            "w8a8",
        ),
        (
            "Snapdragon 8 Elite NPU (Galaxy S25), w8a8, stock export",
            "yolox_s",
            "S25",
            "w8a8",
        ),
        (
            "Snapdragon 8 Gen 1 NPU (Galaxy S22), w8a8, Focus→conv export",
            "yolox_s_focusconv",
            "S22",
            "w8a8",
        ),
    ):
        g = hub[
            (hub["model"] == model)
            & hub["device"].str.contains(dev)
            & (hub["precision"] == prec)
        ]
        if g.empty:
            continue
        m = g["min_ms"].dropna().to_numpy()
        accr = df[
            (df["backend"] == "aihub_tflite")
            & (df["scope"] == "accuracy")
            & (df["model"] == model)
            & df["device"].astype(str).str.contains(dev)
            & (df["precision"] == prec)
        ]
        a = (
            DASH
            if accr.empty
            else f"{accr.iloc[-1]['metric_value'] * 100:.1f} on 200 images (FP32: {accr.iloc[-1].get('ref_value', float('nan')) * 100:.1f})"
        )
        out.append(
            f"| {label} | {np.median(m):.2f} ({m.min():.2f}–{m.max():.2f}) min-of-runs | {DASH} | {a} |"
        )
    return "\n".join(out) + (
        "\n\nGPU rows: scope S1 (model compute, tensors on device), median of 3 fresh-process p50s (min–max), mAP on 4,500 COCO val2017 images "
        "not used for calibration. Phone rows: Qualcomm AI Hub's statistic (minimum over on-device runs), median over 3 jobs."
    )


def main():
    df = load()
    parts = [
        "# EdgeBench results (generated by `make report`; do not edit)\n",
        "## Table 0: headline\n",
        table0(df),
        "",
        "## Table 1: YOLOX-s, batch 1, RTX 4070\n",
        table1(df),
        "\n## Table 2: batch sweep, TensorRT 10 (trtexec), YOLOX-s\n",
        table2(df),
        "\n## Table 3: INT8 ablations, YOLOX-s, TensorRT 10, batch 1\n",
        table3(df),
        "\n## Table 4: Snapdragon via Qualcomm AI Hub\n",
        table4(df),
        "\n## Table 5: LRASPP-MobileNetV3-Large (fallback segmentation model), RTX 4070, batch 1, 520×520\n",
        table1(df, "lraspp_mnv3", ("mIoU", "mF1"), None, head=False),
        "\n## Table 6: measurement scopes, YOLOX-s, TensorRT 10, batch 1\n",
        table6(df),
        "\n## Table 7: INT8 ablations, LRASPP-MobileNetV3-Large, TensorRT 10, batch 1\n",
        table7(df),
        "\n## Table 8: qai_hub_models video classifiers, Conv3d as Conv2d, Snapdragon via AI Hub\n",
        table8(),
        "\n## Table 9: one rank-5 op vs the same data as rank 4, Snapdragon via AI Hub\n",
        table9(),
        "\n## Table 10: qai_hub_models YOLOX, Focus stem as a conv, Snapdragon via AI Hub\n",
        table10(),
        "\n## Table 11: qai_hub_models MobileSAM encoder, rank-4 windows, Snapdragon via AI Hub\n",
        table11(),
    ]
    Path("results/tables.md").write_text("\n".join(parts) + "\n")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
