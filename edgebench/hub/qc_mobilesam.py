"""Profile qai_hub_models' MobileSAM image encoder with and without `patch_tinyvit` options.

The encoder's TinyViT blocks do the window partition and reverse on rank-6 tensors;
`patch_tinyvit(windows=True)` does the same in rank 4 ("rank4"). In the stock TFLite profile the
time goes to two RESHAPEs that flatten the 3x3 depthwise `local_conv` output and to the MLP's
FULLY_CONNECTED layers on rank-3 input; `patch_tinyvit(windows=False, mlp_on_map=True)` runs the
MLP on the (B, H, W, C) map and flattens after it ("mlpmap"). Outputs are identical to stock.
"c2dlinear" applies qai_hub_models' own `Conv2DInplaceLinear` to the TinyViT MLPs instead, the
patch the package already uses for the MobileSAM decoder.

    submit   check equivalence and op ranks, upload, compile and profile x3 for every cell
    infer    run stock and mlpmap on the bundled image on Galaxy S25 (TFLite, QNN DLC)
    collect  write results/raw/qc_mobilesam.json

Usage (in .venv-qaihm):  python -m edgebench.hub.qc_mobilesam submit|infer|collect [--wait]
"""

from __future__ import annotations

import argparse
import collections
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import qai_hub as hub
import qai_hub_models
import torch
import yaml
from mobile_sam.modeling.tiny_vit_sam import TinyViTBlock
from onnx import shape_inference
from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.models.mobilesam import Model
from qai_hub_models.models.templates.sam.model_patches import Conv2DInplaceLinear

from edgebench.hub.tinyvit_rank4 import patch_tinyvit

STATE = Path("results/raw/qc_mobilesam_state.json")
OUT = Path("results/raw/qc_mobilesam.json")
DEVICES = {
    "S25": "Samsung Galaxy S25 (Family)",
    "S24": "Samsung Galaxy S24 (Family)",
    "S23": "Samsung Galaxy S23 (Family)",
    "S22": "Samsung Galaxy S22 (Family)",
    # The exact device named in perf.yaml, to compare with the published number on the same model.
    "S25-base": "Samsung Galaxy S25",
}
# Device names used in perf.yaml for the published numbers.
PUBLISHED_DEVICES = {
    "S25": "Samsung Galaxy S25",
    "S24": "Samsung Galaxy S24",
    "S22": "Samsung Galaxy S22 5G",
}
VARIANTS = ("stock", "rank4", "mlpmap", "c2dlinear")
# Variants whose PyTorch output must equal stock exactly; c2dlinear swaps Linear for a 1x1 Conv2d.
EXACT = ("rank4", "mlpmap")
C2D_TOLERANCE = 1e-3
# (variant, runtime, device)
CELLS = (
    [(v, rt, "S25") for v in VARIANTS for rt in ("TFLITE", "QNN_DLC")]
    + [(v, "ONNX", "S25") for v in ("stock", "mlpmap")]
    + [
        (v, rt, d)
        for d in ("S24", "S23", "S22")
        for v in ("stock", "mlpmap")
        for rt in ("TFLITE", "QNN_DLC")
    ]
)
CELLS += [(v, "TFLITE", "S25-base") for v in ("stock", "mlpmap")]
INFER = [(v, rt, "S25") for v in ("stock", "mlpmap") for rt in ("TFLITE", "QNN_DLC")]
N_PROFILE = 3


def build(variant: str) -> Any:
    encoder = Model.from_pretrained().encoder.eval()
    if variant == "rank4":
        patch_tinyvit(encoder)
    elif variant == "mlpmap":
        patch_tinyvit(encoder, windows=False, mlp_on_map=True)
    elif variant == "c2dlinear":
        # qai_hub_models' own Linear -> 1x1 Conv2d patch, applied to the TinyViT MLPs.
        for block in encoder.modules():
            if isinstance(block, TinyViTBlock):
                block.mlp.fc1 = Conv2DInplaceLinear.from_linear(block.mlp.fc1)
                block.mlp.fc2 = Conv2DInplaceLinear.from_linear(block.mlp.fc2)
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
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for (
        entry
    ) in state.values():  # keys written before devices were added are Galaxy S25 cells
        for key in [
            k
            for k in entry
            if k.count(".") == 2 and k.split(".")[0] in ("compile", "profile")
        ]:
            entry[f"{key}.S25"] = entry.pop(key)
    return state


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
            if entry["max_abs_diff_vs_stock"] > (
                0.0 if variant in EXACT else C2D_TOLERANCE
            ):
                raise RuntimeError(
                    f"{variant} encoder differs from stock: {entry['max_abs_diff_vs_stock']}"
                )
        entry["ops_by_rank"] = ops_by_rank(encoder, example, name)
        if "model_id" not in entry:
            path = Path(f"artifacts/qc_mobilesam_encoder_{variant}.pt")
            torch.jit.save(
                torch.jit.trace(encoder, example, check_trace=False), str(path)
            )
            entry["model_id"] = hub.upload_model(
                str(path), name=f"edgebench qaihm mobilesam encoder {variant}"
            ).model_id
            save_state(state)
        for v, runtime, dev in CELLS:
            key = f"compile.float.{runtime}.{dev}"
            if v != variant or key in entry:
                continue
            options = encoder.get_hub_compile_options(
                TargetRuntime[runtime], Precision.parse("float")
            )
            entry.setdefault("options", {})[runtime] = options
            entry[key] = hub.submit_compile_job(
                model=hub.get_model(entry["model_id"]),
                device=hub.Device(DEVICES[dev]),
                input_specs={name: (shape, spec.dtype)},
                options=options,
                name=f"edgebench qaihm mobilesam encoder {variant} float {runtime} {dev}",
            ).job_id
            save_state(state)
    for variant, runtime, dev in CELLS:
        entry = state[variant]
        key = f"{runtime}.{dev}"
        if f"profile.float.{key}" in entry or f"compile_failed.{key}" in entry:
            continue
        job = hub.get_job(entry[f"compile.float.{key}"])
        compiled = job.get_target_model()
        if compiled is None:
            entry[f"compile_failed.{key}"] = (job.get_status().message or "")[:400]
            print("COMPILE FAILED", variant, key, entry[f"compile_failed.{key}"][:200])
        else:
            entry[f"profile.float.{key}"] = [
                hub.submit_profile_job(
                    model=compiled,
                    device=hub.Device(DEVICES[dev]),
                    name=f"edgebench mobilesam {variant} {key} #{i}",
                ).job_id
                for i in range(N_PROFILE)
            ]
        save_state(state)
    print("SUBMIT_DONE")


def sample(compile_job: hub.CompileJob) -> tuple[str, list[np.ndarray]]:
    """The bundled sample image, laid out as the compiled model expects it."""
    image = Model.from_pretrained().encoder.sample_inputs(use_channel_last_format=False)
    name, data = next(iter(image.items()))
    ((_, (shape, _)),) = compile_job.get_target_shapes().items()
    # --force_channel_last_input: the compiled model takes (N, H, W, C).
    return name, [
        np.ascontiguousarray(x.transpose(0, 2, 3, 1)) if shape[-1] == 3 else x
        for x in data
    ]


def infer() -> None:
    state = load_state()
    for variant, runtime, dev in INFER:
        entry = state[variant]
        key = f"inference.float.{runtime}.{dev}"
        if key in entry:
            continue
        compile_job = hub.get_job(entry[f"compile.float.{runtime}.{dev}"])
        name, data = sample(compile_job)
        entry[key] = hub.submit_inference_job(
            model=compile_job.get_target_model(),
            device=hub.Device(DEVICES[dev]),
            inputs={name: data},
            name=f"edgebench mobilesam {variant} {runtime} {dev} outputs",
        ).job_id
        save_state(state)
        print("inference", variant, runtime, dev, entry[key])


def to_nchw(x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Device output in the reference (N, C, H, W) layout; --force_channel_last_output gives (N, H, W, C)."""
    if x.shape == shape:
        return x
    n, c, h, w = shape
    if x.shape == (n, h, w, c):
        return x.transpose(0, 3, 1, 2)
    raise ValueError(f"unexpected output shape {x.shape} for reference {shape}")


def compare_outputs(state: dict[str, Any], wait: bool) -> dict[str, Any]:
    """Stock vs mlpmap image embeddings on device, and each vs float32 PyTorch on the same image."""
    image = Model.from_pretrained().encoder.sample_inputs(use_channel_last_format=False)
    with torch.no_grad():
        reference = build("stock")(torch.from_numpy(image["image"][0]))
    reference = (reference[0] if isinstance(reference, tuple) else reference).numpy()
    out: dict[str, Any] = {}
    for runtime, dev in sorted({(rt, d) for _, rt, d in INFER}):
        jobs = {
            v: state[v].get(f"inference.float.{runtime}.{dev}")
            for v in ("stock", "mlpmap")
        }
        if not all(jobs.values()):
            continue
        handles = {v: hub.get_job(j) for v, j in jobs.items()}
        if wait:
            for h in handles.values():
                h.wait()
        if not all(h.get_status().success for h in handles.values()):
            continue
        emb = {
            v: np.asarray(
                next(iter(h.download_output_data().values()))[0], dtype=np.float32
            )
            for v, h in handles.items()
        }
        flat = {v: to_nchw(e, reference.shape).ravel() for v, e in emb.items()}

        def cos(a: np.ndarray, b: np.ndarray) -> float:
            return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

        out[f"{runtime}.{dev}"] = {
            "jobs": jobs,
            "output_shape": list(emb["stock"].shape),
            "max_abs_diff_stock_vs_mlpmap": float(
                np.abs(flat["stock"] - flat["mlpmap"]).max()
            ),
            "cosine_stock_vs_mlpmap": cos(flat["stock"], flat["mlpmap"]),
            "cosine_vs_float32_pytorch": {
                v: cos(f, reference.ravel()) for v, f in flat.items()
            },
            "max_abs_diff_vs_float32_pytorch": {
                v: float(np.abs(f - reference.ravel()).max()) for v, f in flat.items()
            },
        }
    return out


def published() -> dict[str, dict[str, float]]:
    """The encoder's float latencies in the installed package's perf.yaml, by device and runtime."""
    perf = yaml.safe_load(
        (
            Path(qai_hub_models.__file__).parent / "models" / "mobilesam" / "perf.yaml"
        ).read_text()
    )
    out: dict[str, dict[str, float]] = {}
    for dev, name in PUBLISHED_DEVICES.items():
        for r in perf["performance_metrics"]:
            if (
                r.get("component") == "encoder"
                and r["device"] == name
                and r["precision"] == "PRECISION_FLOAT"
            ):
                out.setdefault(dev, {})[r["runtime"].removeprefix("RUNTIME_")] = r[
                    "metrics"
                ]["inference_time_milliseconds"]
    return out


def collect(wait: bool) -> None:
    state = load_state()
    runs = []
    for variant, runtime, dev in CELLS:
        for i, job_id in enumerate(
            state[variant].get(f"profile.float.{runtime}.{dev}", [])
        ):
            job = hub.get_job(job_id)
            if wait:
                job.wait()
            status = job.get_status()
            row: dict[str, Any] = {
                "variant": variant,
                "runtime": runtime,
                "device": dev,
                "repeat": i,
                "job_id": job_id,
                "status": status.code,
            }
            if status.failure:
                row["message"] = (status.message or "")[:300]
            if status.success:
                profile = job.download_profile()
                layers = profile.get("execution_detail", [])
                total = sum(layer.get("execution_time", 0) for layer in layers) or 1
                by_type: dict[str, float] = collections.defaultdict(float)
                for layer in layers:
                    by_type[layer.get("type", "?")] += layer.get("execution_time", 0)
                row["min_ms"] = (
                    profile["execution_summary"]["estimated_inference_time"] / 1000
                )
                row["layers"] = dict(
                    collections.Counter(
                        layer.get("compute_unit", "?") for layer in layers
                    )
                )
                row["time_share_by_type"] = sorted(
                    ((k, round(v / total, 3)) for k, v in by_type.items()),
                    key=lambda kv: -kv[1],
                )[:6]
            runs.append(row)
    result = {
        "devices": DEVICES,
        "published_ms": published(),
        "state": state,
        "runs": runs,
        "outputs": compare_outputs(state, wait),
    }
    OUT.write_text(json.dumps(result, indent=1))
    for variant, runtime, dev in CELLS:
        times = sorted(
            round(r["min_ms"], 2)
            for r in runs
            if (r["variant"], r["runtime"], r["device"]) == (variant, runtime, dev)
            and "min_ms" in r
        )
        print(f"{variant:7s} {runtime:8s} {dev} {times}")
    print(json.dumps(result["outputs"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["submit", "infer", "collect"])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    {"submit": submit, "infer": infer, "collect": lambda: collect(args.wait)}[
        args.stage
    ]()
