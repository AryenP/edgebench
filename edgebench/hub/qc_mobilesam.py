"""Profile qai_hub_models' MobileSAM image encoder with and without `patch_tinyvit` options.

The published Galaxy S25 float latency of the encoder is 428.9 ms on TFLite and 48.9 ms on
QNN DLC with every layer on the NPU (perf.yaml, qai-hub-models 0.68.0). Its TinyViT blocks do
the window partition and reverse on rank-6 tensors; `patch_tinyvit` does the same in rank 4
("rank4"). In the stock TFLite profile two RESHAPEs that flatten the 3x3 depthwise `local_conv`
output take about 140 ms each; "mlpmap" runs the MLP on the map and flattens after it instead.

    submit   check equivalence and op ranks, upload, compile (TFLite, QNN DLC) and profile x3
    collect  write results/raw/qc_mobilesam.json

Usage (in .venv-qaihm):  python -m edgebench.hub.qc_mobilesam submit|collect [--wait]
"""

from __future__ import annotations

import argparse
import collections
import io
import json
from pathlib import Path
from typing import Any

import onnx
import qai_hub as hub
import qai_hub_models
import torch
import yaml
from onnx import shape_inference
from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.models.mobilesam import Model

from edgebench.hub.tinyvit_rank4 import patch_tinyvit

STATE = Path("results/raw/qc_mobilesam_state.json")
OUT = Path("results/raw/qc_mobilesam.json")
DEVICE = "Samsung Galaxy S25 (Family)"
RUNTIMES = ("TFLITE", "QNN_DLC")
VARIANTS = ("stock", "rank4", "mlpmap")
N_PROFILE = 3


def build(variant: str) -> Any:
    encoder = Model.from_pretrained().encoder.eval()
    if variant == "rank4":
        patch_tinyvit(encoder)
    elif variant == "mlpmap":
        patch_tinyvit(encoder, windows=False, mlp_on_map=True)
    return encoder


def ops_by_rank(
    model: torch.nn.Module, example: torch.Tensor, input_name: str
) -> dict[str, int]:
    """Count ONNX nodes by the largest rank among their inputs and outputs."""
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        (example,),
        buffer,
        opset_version=17,
        dynamo=False,
        input_names=[input_name],
    )
    graph = shape_inference.infer_shapes(onnx.load_from_string(buffer.getvalue())).graph
    rank = {
        v.name: len(v.type.tensor_type.shape.dim)
        for v in [*graph.value_info, *graph.input, *graph.output]
        if v.type.tensor_type.HasField("shape")
    }
    counts: collections.Counter[str] = collections.Counter()
    for node in graph.node:
        r = max(rank.get(t, 0) for t in [*node.input, *node.output] if t)
        counts[f"{node.op_type}@{r}" if r >= 5 else "rank<=4"] += 1
    return dict(counts)


def load_state() -> dict[str, Any]:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict[str, Any]) -> None:
    STATE.write_text(json.dumps(state, indent=1))


def submit() -> None:
    state = load_state()
    reference = None
    for variant in VARIANTS:
        entry = state.setdefault(variant, {})
        encoder = build(variant)
        name, spec = next(iter(encoder.get_input_spec().items()))
        shape = tuple(spec.shape)
        example = torch.rand(shape, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            output = encoder(example)
        output = output[0] if isinstance(output, tuple) else output
        if variant == "stock":
            reference = output
        else:
            entry["max_abs_diff_vs_stock"] = float((output - reference).abs().max())
            if entry["max_abs_diff_vs_stock"] != 0.0:
                raise RuntimeError(
                    f"{variant} encoder differs from stock: {entry['max_abs_diff_vs_stock']}"
                )
        entry["ops_by_rank"] = ops_by_rank(encoder, example, name)
        print(variant, entry["ops_by_rank"], entry.get("max_abs_diff_vs_stock", ""))
        if "model_id" not in entry:
            path = Path(f"artifacts/qc_mobilesam_encoder_{variant}.pt")
            torch.jit.save(
                torch.jit.trace(encoder, example, check_trace=False), str(path)
            )
            entry["model_id"] = hub.upload_model(
                str(path), name=f"edgebench qaihm mobilesam encoder {variant}"
            ).model_id
            save_state(state)
        for runtime in RUNTIMES:
            key = f"compile.float.{runtime}"
            if key in entry:
                continue
            options = encoder.get_hub_compile_options(
                TargetRuntime[runtime], Precision.parse("float")
            )
            entry.setdefault("options", {})[runtime] = options
            entry[key] = hub.submit_compile_job(
                model=hub.get_model(entry["model_id"]),
                device=hub.Device(DEVICE),
                input_specs={name: (shape, spec.dtype)},
                options=options,
                name=f"edgebench qaihm mobilesam encoder {variant} float {runtime}",
            ).job_id
            save_state(state)
    for variant, entry in state.items():
        for runtime in RUNTIMES:
            if (
                f"profile.float.{runtime}" in entry
                or f"compile_failed.{runtime}" in entry
            ):
                continue
            job = hub.get_job(entry[f"compile.float.{runtime}"])
            compiled = job.get_target_model()
            if compiled is None:
                entry[f"compile_failed.{runtime}"] = (job.get_status().message or "")[
                    :400
                ]
                print(
                    "COMPILE FAILED",
                    variant,
                    runtime,
                    entry[f"compile_failed.{runtime}"][:200],
                )
            else:
                entry[f"profile.float.{runtime}"] = [
                    hub.submit_profile_job(
                        model=compiled,
                        device=hub.Device(DEVICE),
                        name=f"edgebench mobilesam {variant} {runtime} #{i}",
                    ).job_id
                    for i in range(N_PROFILE)
                ]
            save_state(state)
    print("SUBMIT_DONE")


def published() -> dict[str, float]:
    """The encoder's float Galaxy S25 latencies in the installed package's perf.yaml, by runtime."""
    perf = yaml.safe_load(
        (
            Path(qai_hub_models.__file__).parent / "models" / "mobilesam" / "perf.yaml"
        ).read_text()
    )
    return {
        r["runtime"].removeprefix("RUNTIME_"): r["metrics"][
            "inference_time_milliseconds"
        ]
        for r in perf["performance_metrics"]
        if r.get("component") == "encoder"
        and r["device"] == "Samsung Galaxy S25"
        and r["precision"] == "PRECISION_FLOAT"
    }


def collect(wait: bool) -> None:
    state = load_state()
    runs = []
    for variant, entry in state.items():
        for runtime in RUNTIMES:
            for i, job_id in enumerate(entry.get(f"profile.float.{runtime}", [])):
                job = hub.get_job(job_id)
                if wait:
                    job.wait()
                status = job.get_status()
                row: dict[str, Any] = {
                    "variant": variant,
                    "runtime": runtime,
                    "repeat": i,
                    "job_id": job_id,
                    "status": status.code,
                }
                if status.success:
                    profile = job.download_profile()
                    layers = profile.get("execution_detail", [])
                    total = sum(layer.get("execution_time", 0) for layer in layers) or 1
                    by_type: dict[str, float] = collections.defaultdict(float)
                    for layer in layers:
                        by_type[layer.get("type", "?")] += layer.get(
                            "execution_time", 0
                        )
                    row["min_ms"] = (
                        profile["execution_summary"]["estimated_inference_time"] / 1000
                    )
                    row["time_share_by_type"] = sorted(
                        ((k, round(v / total, 3)) for k, v in by_type.items()),
                        key=lambda kv: -kv[1],
                    )[:6]
                runs.append(row)
    OUT.write_text(
        json.dumps(
            {
                "device": DEVICE,
                "published_ms": published(),
                "state": state,
                "runs": runs,
            },
            indent=1,
        )
    )
    for runtime in RUNTIMES:
        for variant in VARIANTS:
            rows = [
                r
                for r in runs
                if (r["variant"], r["runtime"]) == (variant, runtime) and "min_ms" in r
            ]
            print(
                runtime,
                variant,
                sorted(round(r["min_ms"], 2) for r in rows),
                rows[0]["time_share_by_type"] if rows else "",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["submit", "collect"])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.stage == "submit":
        submit()
    else:
        collect(args.wait)
