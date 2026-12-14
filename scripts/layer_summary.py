"""Print the layer-analysis facts the write-up cites."""
import json
la = json.load(open("results/layer_analysis.json"))
for k in ("yolox_s.fp16.b1", "yolox_s.int8_entropy.b1", "yolox_s.int8_headfp16.b1", "yolox_s.fp16.b32", "yolox_s.int8_entropy.b32",
          "lraspp_mnv3.fp16.b1", "lraspp_mnv3.int8_entropy.b1"):
    a = la.get(k)
    if not a or "error" in a:
        print(k, a); continue
    print(f"\n== {k}: layers={a['n_layers']} total={a['total_ms']:.3f} ms reformat n={a['n_reformat']} "
          f"{a['reformat_ms']:.3f} ms ({a['reformat_time_pct']:.1f}%) boundaries={a['reformat_boundaries']}")
    print("   dtype counts", a["dtype_counts"], "dtype time", {x: round(v, 3) for x, v in a["dtype_time_ms"].items()})
    print("   type counts", a["layer_type_counts"])
    print("   type time", {x: round(v, 3) for x, v in sorted(a["layer_type_time_ms"].items(), key=lambda t: -t[1])})
    print(f"   layers <10us: {a['n_layers_under_10us']} = {a['time_in_layers_under_10us_pct']:.1f}% of time")
    print("   top:", [(t["name"][:38], t["dtype"], round(t["ms"], 4)) for t in a["top_layers"][:6]])
    print("   non-int8:", [(t["name"][:46], t["type"], t["dtype"], round(t["ms"], 4)) for t in a["non_int8_layers_by_time"][:8]])
