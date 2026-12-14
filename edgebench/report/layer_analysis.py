"""Per-layer evidence for the write-up: joins trtexec --exportLayerInfo (types, datatypes)
with --exportProfile (per-layer time) for every engine -> results/layer_analysis.json.
"""
import json
import re
from collections import Counter
from pathlib import Path


def dtype_of(layer):
    outs = layer.get("Outputs") or []
    s = (outs[0].get("Format/Datatype", "") if outs else "").lower()
    if "int8" in s:
        return "Int8"
    if "half" in s or "fp16" in s:
        return "Half"
    return "Float"


def in_dtype(layer):
    ins = layer.get("Inputs") or []
    s = (ins[0].get("Format/Datatype", "") if ins else "").lower()
    return "Int8" if "int8" in s else "Half" if ("half" in s or "fp16" in s) else "Float"


def is_reformat(layer):
    return layer.get("LayerType") == "Reformat" or "Reformatting CopyNode" in layer.get("Name", "")


def analyse(layers_path, profile_path):
    L = json.loads(Path(layers_path).read_text())
    layers = L["Layers"] if isinstance(L, dict) else L
    layers = [x for x in layers if isinstance(x, dict)]
    prof = {}
    if Path(profile_path).exists():
        for p in json.loads(Path(profile_path).read_text()):
            if "name" in p:
                prof[p["name"]] = float(p.get("averageMs", 0.0))
    total = sum(prof.values())
    ref = [x for x in layers if is_reformat(x)]
    ref_ms = sum(prof.get(x["Name"], 0.0) for x in ref)
    by_dtype_ms, by_type_ms = Counter(), Counter()
    for x in layers:
        t = prof.get(x["Name"], 0.0)
        by_dtype_ms[dtype_of(x)] += t
        by_type_ms[x.get("LayerType", "?")] += t
    boundary = Counter(f"{in_dtype(x)}->{dtype_of(x)}" for x in ref)
    not_int8 = [{"name": x["Name"][:120], "type": x.get("LayerType"), "dtype": dtype_of(x), "ms": prof.get(x["Name"], 0.0)}
                for x in layers if dtype_of(x) != "Int8" and not is_reformat(x)]
    top = sorted(({"name": re.sub(r"^__myl_", "", x["Name"])[:80], "type": x.get("LayerType"), "dtype": dtype_of(x),
                   "ms": prof.get(x["Name"], 0.0)} for x in layers), key=lambda d: -d["ms"])
    small = [t for t in prof.values() if t < 0.01]
    return {"n_layers": len(layers), "total_ms": total, "n_reformat": len(ref), "reformat_ms": ref_ms,
            "reformat_time_pct": 100 * ref_ms / total if total else None,
            "reformat_boundaries": dict(boundary),
            "dtype_counts": dict(Counter(dtype_of(x) for x in layers)),
            "dtype_time_ms": dict(by_dtype_ms), "layer_type_counts": dict(Counter(x.get("LayerType", "?") for x in layers)),
            "layer_type_time_ms": dict(by_type_ms),
            "n_layers_under_10us": len(small), "time_in_layers_under_10us_pct": 100 * sum(small) / total if total else None,
            "non_int8_layers_by_time": sorted(not_int8, key=lambda d: -d["ms"])[:25],
            "top_layers": top[:20]}


def main():
    out = {}
    for lp in sorted(Path("results/raw/layers").glob("layers_*.trt10.json")):
        key = lp.name[len("layers_"):-len(".trt10.json")]
        pp = Path("results/raw/profiles") / f"profile_{key}.trt10.json"
        try:
            out[key] = analyse(lp, pp)
        except Exception as e:
            out[key] = {"error": str(e)}
            continue
        a = out[key]
        print(f"{key}: layers={a['n_layers']} total={a['total_ms']:.3f}ms reformat={a['n_reformat']} "
              f"({(a['reformat_time_pct'] or 0):.1f}% of time) dtypes={a['dtype_counts']}")
    Path("results/layer_analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
