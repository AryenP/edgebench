"""Audit a compiled .tflite model: ops and profiled time by type and tensor rank, the slowest ops,
and the cost of each PAD.

    python -m edgebench.hub.tflite_op_audit model.tflite [--profile profile.json] [--out audit.json]

`--profile` is a downloaded AI Hub profile (`ProfileJob.download_profile()`); its per-layer
times are matched to ops by output tensor name.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import tflite

OP_NAMES = {
    getattr(tflite.BuiltinOperator, k): k
    for k in dir(tflite.BuiltinOperator)
    if not k.startswith("_")
}


def audit(model_path: Path, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    model = tflite.Model.GetRootAsModel(model_path.read_bytes(), 0)
    graph = model.Subgraphs(0)

    def shape(index: int) -> list[int]:
        tensor = graph.Tensors(index)
        return [int(v) for v in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []

    times = {
        d["name"]: d["execution_time"] / 1000
        for d in (profile or {}).get("execution_detail", [])
    }
    ops_by_rank: dict[str, int] = {}
    ms_by_rank: dict[str, float] = {}
    timed = []
    pads = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        name = OP_NAMES.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), "?")
        inputs = [
            shape(op.Inputs(j)) for j in range(op.InputsLength()) if op.Inputs(j) >= 0
        ]
        outputs = [shape(op.Outputs(j)) for j in range(op.OutputsLength())]
        key = f"{name}@{max(len(s) for s in inputs + outputs)}"
        ops_by_rank[key] = ops_by_rank.get(key, 0) + 1
        tensor = graph.Tensors(op.Outputs(0)).Name().decode()
        ms = times.get(tensor)
        if ms is not None:
            ms_by_rank[key] = ms_by_rank.get(key, 0.0) + ms
            timed.append(
                {"op": key, "tensor": tensor, "in": inputs, "out": outputs, "ms": ms}
            )
        if name == "PAD":
            pads.append(
                {
                    "tensor": tensor,
                    "in": inputs[0],
                    "out": outputs[0],
                    "profiled_ms": ms,
                    "ns_per_output_element": round(ms * 1e6 / math.prod(outputs[0]), 1)
                    if ms
                    else None,
                }
            )
    return {
        "ops_by_type_and_rank": ops_by_rank,
        "ms_by_type_and_rank": {
            k: round(v, 3) for k, v in sorted(ms_by_rank.items(), key=lambda kv: -kv[1])
        },
        "slowest_ops": sorted(timed, key=lambda t: -t["ms"])[:15],
        "pads": pads,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(
        args.model, json.loads(args.profile.read_text()) if args.profile else None
    )
    print(json.dumps(result["ops_by_type_and_rank"]))
    print(json.dumps(result["ms_by_type_and_rank"]))
    for op in result["slowest_ops"]:
        print(op)
    for pad in result["pads"]:
        print(pad)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))
