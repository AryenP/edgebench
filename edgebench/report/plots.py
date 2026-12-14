"""Plots from results/results.csv (+ layer_analysis.json) -> results/plots/*.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from edgebench.report.tables import acc, lat, load

# Categorical slots in fixed order (color follows the entity = precision / variant).
C = {"fp32": "#257de0", "fp16": "#f47230", "int8": "#00b894", "int8h": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PREC = [("fp32", "FP32 (TF32)", ("fp32", "")), ("fp16", "FP16", ("fp16", "")),
        ("int8", "INT8 (entropy)", ("int8", "entropy")), ("int8h", "INT8 (head FP16)", ("int8", "headfp16"))]
OUT = Path("results/plots")


def style(ax, xl=None, yl=None, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xl:
        ax.set_xlabel(xl, color=INK2, fontsize=9)
    if yl:
        ax.set_ylabel(yl, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("plot", name)


def grouped(ax, df, model, backends, precs):
    w = 0.8 / len(precs)
    for j, (key, label, (p, v)) in enumerate(precs):
        xs, ys, lo, hi = [], [], [], []
        for i, (bk, _) in enumerate(backends):
            vv = ("fp16", "autocast") if (bk == "torch_eager" and p == "fp16") else ("int8", "ort") if (bk == "ort_cpu" and p == "int8" and v == "entropy") else (p, v)
            r = lat(df, model, bk, *vv)
            if r is None:
                continue
            xs.append(i + (j - (len(precs) - 1) / 2) * w)
            ys.append(r["med"]); lo.append(r["med"] - r["lo"]); hi.append(r["hi"] - r["med"])
        if not xs:
            continue
        ax.bar(xs, ys, w * 0.86, color=C[key], label=label, yerr=[lo, hi],
               error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
        for x, y in zip(xs, ys):
            ax.text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(backends)))
    ax.set_xticklabels([b[1] for b in backends])


def p_latency(df, model="yolox_s", name="latency_by_backend.png", title="YOLOX-s, batch 1, RTX 4070"):
    gpu = [(b, l) for b, l in (("torch_eager", "PyTorch\neager"), ("trt_trtexec", "TensorRT 10\n(trtexec)"),
                               ("trt_python_graph", "TensorRT 10\n(python,\nCUDA graph)"), ("trt11_trtexec", "TensorRT 11\n(trtexec)"),
                               ("ort_trt", "ORT\nTensorRT EP"), ("ort_cuda", "ORT\nCUDA EP"))
           if lat(df, model, b, "fp32") is not None]
    precs = [p for p in PREC if any(lat(df, model, b, *p[2]) for b, _ in gpu)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [max(len(gpu), 1), 1.2]})
    grouped(a1, df, model, gpu, precs)
    style(a1, yl="p50 latency, ms (model compute, S1)", title=f"{title}: latency by backend and precision")
    a1.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", labelcolor=INK2)
    grouped(a2, df, model, [("ort_cpu", "ORT CPU EP")], [PREC[0], ("int8", "INT8 (ORT QDQ)", ("int8", "entropy"))])
    style(a2, title="Host CPU (separate scale)")
    fig.text(0.01, -0.02, "Bars: median of 3 per-process p50s; whiskers: min–max of the p50s.", fontsize=8, color=INK2)
    save(fig, name)


def p_pareto(df, model="yolox_s"):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    labels = {"trt_python": "TRT", "ort_trt": "ORT-TRT", "ort_cuda": "ORT-CUDA", "ort_cpu": "ORT-CPU"}
    pts = []
    for bk, bl in labels.items():
        for key, pl, (p, v) in PREC + [("int8", "INT8 (max)", ("int8", "max")), ("int8", "INT8 (ORT)", ("int8", "ort"))]:
            a = acc(df, model, bk, p, v, "mAP50-95", "eval")
            r = lat(df, model, "trt_trtexec" if bk == "trt_python" else bk, p, v)
            if a is None or r is None:
                continue
            pts.append((r["med"], a, key, bl + {"max": " (max calib.)", "ort": " (ORT quantizer)"}.get(v, "")))
    pts.sort()
    top = max(p[1] for p in pts) if pts else 0
    prev_x, prev_dy = None, 30
    for x, y, key, lab in pts:
        ax.scatter([x], [y], s=46, color=C[key], edgecolor="white", linewidth=1.2, zorder=3)
        if top - y < 0.05:  # the FP32/FP16 points share one accuracy: stagger their labels
            dy = {8: 19, 19: 30, 30: 8}[prev_dy] if prev_x and x / prev_x < 2.2 else 8  # step labels of close neighbours
            ax.annotate(lab, (x, y), xytext=(0, dy), textcoords="offset points", fontsize=7, color=INK2, ha="center")
            prev_x, prev_dy = x, dy
        else:
            ax.annotate(lab, (x, y), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_ylim(top=top + 0.55)
    ax.set_xscale("log")
    style(ax, xl="p50 latency, ms (log scale, S1, batch 1)", yl="COCO mAP50-95 (4,500 eval images)",
          title="YOLOX-s: accuracy vs latency, one point per configuration")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for key, pl, _ in PREC:
        ax.scatter([], [], s=46, color=C[key], label=pl)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK2, title="colour = precision, label = backend", title_fontsize=7)
    save(fig, "accuracy_vs_latency.png")


def p_batch(df, model="yolox_s"):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, label, (p, v) in (PREC[1], PREC[2]):
        xs, ys = [], []
        for b in (1, 8, 32):
            r = lat(df, model, "trt_trtexec", p, v, b)
            if r:
                xs.append(b); ys.append(b / r["med"] * 1e3)
        if xs:
            ax.plot(xs, ys, color=C[key], linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{label}  {ys[-1]:.0f} img/s", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                        fontsize=8, color=INK, va="center")
            for x, y in zip(xs[:-1], ys[:-1]):
                ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 7 if key == "int8" else -13), textcoords="offset points",
                            fontsize=7, color=INK2, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 32]); ax.set_xticklabels(["1", "8", "32"])
    ax.set_xlim(0.8, 90)
    style(ax, xl="batch size", yl="throughput, img/s", title="YOLOX-s on TensorRT 10: FP16 vs INT8 across batch size")
    save(fig, "batch_sweep.png")


def p_layers():
    p = Path("results/layer_analysis.json")
    if not p.exists():
        return
    la = json.loads(p.read_text())
    keys = [("yolox_s.fp16.b1", "FP16", "fp16"), ("yolox_s.int8_entropy.b1", "INT8 (entropy)", "int8")]
    if not all(k in la for k, _, _ in keys):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (k, label, ck) in zip(axes, keys):
        L = la[k]
        top = L["top_layers"][:15]
        names = [f"{t['name'][:44]}" for t in top] + ["All Reformat layers (total)"]
        vals = [t["ms"] for t in top] + [L["reformat_ms"]]
        cols = [C[ck]] * len(top) + [INK2]
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, 0.7, color=cols)
        for yy, v in zip(y, vals):
            ax.text(v, yy, f" {v * 1e3:.0f} µs", va="center", fontsize=7, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7)
        style(ax, xl="average time per inference, ms",
              title=f"{label}: {L['n_layers']} layers, {L['total_ms']:.2f} ms profiled, {L['n_reformat']} Reformat")
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.suptitle("YOLOX-s, TensorRT 10, batch 1: top 15 layers by time, plus the Reformat total", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, "layer_breakdown.png")


def p_hub(df, model="yolox_s"):
    """Small multiples (one panel per device, shared y): stock export vs Focus->conv export, float vs 8-bit."""
    from matplotlib.patches import Patch
    hub = df[(df["backend"] == "aihub_tflite") & (df["scope"] == "on-device")]
    if hub.empty:
        return
    panels = [("RTX 4070, TensorRT", [("stock\nexport", [("fp16", lat(df, model, "trt_trtexec", "fp16", "", col="min_ms")),
                                                             ("int8", lat(df, model, "trt_trtexec", "int8", "entropy", col="min_ms"))])])]
    for dev, name in (("S25", "Galaxy S25 NPU (Snapdragon 8 Elite)"), ("S22", "Galaxy S22 NPU (Snapdragon 8 Gen 1)")):
        groups = []
        for mk, glabel in ((model, "stock\nexport"), (model + "_focusconv", "Focus→conv\nexport")):
            vals = []
            for prec, key in (("float", "fp16"), ("w8a8", "int8")):
                g = hub[(hub["model"] == mk) & hub["device"].str.contains(dev) & (hub["precision"] == prec)]
                vals.append((key, {"med": float(g["min_ms"].median())} if not g.empty else None))
            groups.append((glabel, vals))
        panels.append((name, groups))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, gridspec_kw={"width_ratios": [1, 2, 2]})
    for ax, (title, groups) in zip(axes, panels):
        for gi, (glabel, vals) in enumerate(groups):
            for j, (key, r) in enumerate(vals):
                if not r:
                    continue
                x = gi + (j - 0.5) * 0.36
                ax.bar(x, r["med"], 0.34, color=C[key])
                ax.text(x, r["med"], f"{r['med']:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        style(ax, yl="minimum latency, ms" if ax is axes[0] else None, title=title)
        ax.title.set_fontsize(9)
    axes[1].legend(handles=[Patch(color=C["fp16"], label="float / FP16"), Patch(color=C["int8"], label="8-bit (INT8 Q/DQ, w8a8)")],
                   frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    fig.suptitle("YOLOX-s 640×640, batch 1: Snapdragon NPU (Qualcomm AI Hub) vs RTX 4070", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.04, "Different statistics by source: GPU = min over ≥1,000 trtexec iterations (median of 3 runs); "
             "AI Hub = min over its on-device runs (median of 3 jobs).", fontsize=8, color=INK2)
    save(fig, "snapdragon_vs_rtx4070.png")


def main():
    df = load()
    p_latency(df)
    if not df[df["model"] == "lraspp_mnv3"].empty:
        p_latency(df, "lraspp_mnv3", "latency_by_backend_seg.png", "LRASPP-MobileNetV3, batch 1, RTX 4070")
    p_pareto(df)
    p_batch(df)
    p_layers()
    p_hub(df)


if __name__ == "__main__":
    main()
