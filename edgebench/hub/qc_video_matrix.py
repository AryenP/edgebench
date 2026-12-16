"""Profile Qualcomm AI Hub Models' video classifiers with and without `VideoResNetAs2d`.

Each model is exported with qai_hub_models' own recipe (`Model.get_hub_compile_options`); the
only difference between the two variants is that `model.model` is wrapped in `VideoResNetAs2d`.

    models      resnet_2plus1d, resnet_mixed, resnet_3d   (torchvision Kinetics-400 weights)
    float       TFLite on Galaxy S25 / S24 / S23, QNN DLC and ONNX on S25
    w8a8        TFLite on Galaxy S25 / S24 / S23, QNN DLC and ONNX on S25
    repeats     3 profile jobs per cell

w8a8 calibration uses eight clips cut from the one video bundled with the models. That is
enough to measure latency; it says nothing about quantized accuracy, which is not evaluated here.

Usage (in .venv-qaihm):  python -m edgebench.hub.qc_video_matrix submit|collect [--wait]
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import qai_hub as hub
import torch
from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.datasets.kinetics400.video_utils import (
    preprocess_video_kinetics_400,
)
from qai_hub_models.models.templates.video_classifier.model import INPUT_VIDEO_PATH

from edgebench.hub.conv3d_as_conv2d import VideoResNetAs2d

STATE = Path("results/raw/qc_video_matrix_state.json")
OUT = Path("results/raw/qc_video_matrix.json")
DEVICES = {
    "S25": "Samsung Galaxy S25 (Family)",
    "S24": "Samsung Galaxy S24 (Family)",
    "S23": "Samsung Galaxy S23 (Family)",
}
MODELS = ("resnet_2plus1d", "resnet_mixed", "resnet_3d")
VARIANTS = ("stock", "conv2d")
# (precision, runtime, device key)
CELLS = (
    ("float", "TFLITE", "S25"),
    ("float", "TFLITE", "S24"),
    ("float", "TFLITE", "S23"),
    ("float", "QNN_DLC", "S25"),
    ("float", "ONNX", "S25"),
    ("w8a8", "TFLITE", "S25"),
    ("w8a8", "TFLITE", "S24"),
    ("w8a8", "TFLITE", "S23"),
    ("w8a8", "QNN_DLC", "S25"),
    ("w8a8", "ONNX", "S25"),
)
N_PROFILE = 3
N_CALIBRATION = 8
EQUIVALENCE_TOL = 1e-3


def build(model_id: str, variant: str) -> Any:
    """Load a qai_hub_models video classifier, optionally rewritten to 4-D."""
    model = importlib.import_module(
        f"qai_hub_models.models.{model_id}"
    ).Model.from_pretrained()
    if variant == "conv2d":
        model.model = VideoResNetAs2d(model.model)
    return model.eval()


def compile_options(model: Any, runtime: str, precision: str) -> str:
    return model.get_hub_compile_options(
        TargetRuntime[runtime], Precision.parse(precision)
    )


def calibration_clips(name: str, num_frames: int) -> dict[str, list[np.ndarray]]:
    """Cut N_CALIBRATION evenly spaced clips from the video bundled with the models."""
    # Decoded with OpenCV: qai_hub_models' own reader needs a system FFmpeg for torchcodec.
    capture = cv2.VideoCapture(str(INPUT_VIDEO_PATH.fetch()))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if len(frames) < num_frames:
        raise RuntimeError(f"sample video has only {len(frames)} frames")
    video = preprocess_video_kinetics_400(torch.from_numpy(np.stack(frames)))
    starts = np.linspace(0, len(frames) - num_frames, N_CALIBRATION).astype(int)
    return {name: [video[None, :, s : s + num_frames].numpy() for s in starts]}


def load_state() -> dict[str, Any]:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict[str, Any]) -> None:
    STATE.write_text(json.dumps(state, indent=1))


def target_model(job_id: str) -> hub.Model:
    model = hub.get_job(job_id).get_target_model()
    if model is None:
        raise RuntimeError(f"job {job_id} produced no model")
    return model


def submit() -> None:
    state = load_state()
    for model_id in MODELS:
        reference: list[torch.Tensor] = []
        for variant in VARIANTS:
            entry = state.setdefault(f"{model_id}.{variant}", {})
            model = build(model_id, variant)
            name, spec = next(iter(model.get_input_spec().items()))
            input_specs = {name: (tuple(spec.shape), spec.dtype)}
            clips = [
                torch.rand(
                    tuple(spec.shape), generator=torch.Generator().manual_seed(seed)
                )
                for seed in range(3)
            ]
            with torch.no_grad():
                outputs = [model(clip) for clip in clips]
            if variant == "stock":
                reference = outputs
            else:
                diff = max(
                    float((a - b).abs().max())
                    for a, b in zip(reference, outputs, strict=True)
                )
                same_top1 = all(
                    int(a.argmax()) == int(b.argmax())
                    for a, b in zip(reference, outputs, strict=True)
                )
                entry["max_abs_diff_probs"], entry["top1_same"] = diff, same_top1
                if diff > EQUIVALENCE_TOL or not same_top1:
                    raise RuntimeError(
                        f"{model_id}: rewritten model differs from stock ({diff})"
                    )
            if "model_id" not in entry:
                path = Path(f"artifacts/qcv_{model_id}_{variant}.pt")
                torch.jit.save(
                    torch.jit.trace(model, clips[0], check_trace=False), str(path)
                )
                entry["model_id"] = hub.upload_model(
                    str(path), name=f"edgebench qaihm {model_id} {variant}"
                ).model_id
                save_state(state)
            source = hub.get_model(entry["model_id"])
            if "quantize" not in entry:
                onnx_job = hub.submit_compile_job(
                    model=source,
                    device=hub.Device(DEVICES["S25"]),
                    input_specs=input_specs,
                    options=compile_options(model, "ONNX", "float"),
                    name=f"edgebench qaihm {model_id} {variant} onnx",
                )
                entry["onnx"] = onnx_job.job_id
                save_state(state)
                entry["quantize"] = hub.submit_quantize_job(
                    model=target_model(entry["onnx"]),
                    calibration_data=calibration_clips(name, spec.shape[2]),
                    weights_dtype=hub.QuantizeDtype.INT8,
                    activations_dtype=hub.QuantizeDtype.INT8,
                    name=f"edgebench qaihm {model_id} {variant} w8a8",
                ).job_id
                save_state(state)
            for precision, runtime, device in CELLS:
                key = f"compile.{precision}.{runtime}.{device}"
                if key in entry:
                    continue
                options = compile_options(model, runtime, precision)
                entry.setdefault("options", {})[f"{precision}.{runtime}"] = options
                entry[key] = hub.submit_compile_job(
                    model=source
                    if precision == "float"
                    else target_model(entry["quantize"]),
                    device=hub.Device(DEVICES[device]),
                    input_specs=input_specs,
                    options=options,
                    name=f"edgebench qaihm {model_id} {variant} {precision} {runtime} {device}",
                ).job_id
                save_state(state)
                print(
                    "compile", model_id, variant, precision, runtime, device, entry[key]
                )
    for cell, entry in state.items():
        for precision, runtime, device in CELLS:
            key = f"{precision}.{runtime}.{device}"
            if f"profile.{key}" in entry or f"compile_failed.{key}" in entry:
                continue
            job = hub.get_job(entry[f"compile.{key}"])
            compiled = job.get_target_model()
            if compiled is None:
                entry[f"compile_failed.{key}"] = (job.get_status().message or "")[:400]
                print("COMPILE FAILED", cell, key, entry[f"compile_failed.{key}"][:200])
            else:
                entry[f"profile.{key}"] = [
                    hub.submit_profile_job(
                        model=compiled,
                        device=hub.Device(DEVICES[device]),
                        name=f"edgebench qaihm {cell} {key} #{i}",
                    ).job_id
                    for i in range(N_PROFILE)
                ]
                print("profile", cell, key, entry[f"profile.{key}"])
            save_state(state)
    print("SUBMIT_DONE")


def profile_row(job_id: str, wait: bool) -> dict[str, Any]:
    job = hub.get_job(job_id)
    if wait:
        job.wait()
    status = job.get_status()
    row: dict[str, Any] = {"job_id": job_id, "status": status.code}
    if status.failure:
        row["message"] = (status.message or "")[:300]
    if not status.success:
        return row
    profile = job.download_profile()
    layers = profile.get("execution_detail", [])
    total = sum(layer.get("execution_time", 0) for layer in layers) or 1
    by_type: dict[str, float] = {}
    units: dict[str, int] = {}
    for layer in layers:
        by_type[layer.get("type", "?")] = by_type.get(
            layer.get("type", "?"), 0
        ) + layer.get("execution_time", 0)
        units[layer.get("compute_unit", "?")] = (
            units.get(layer.get("compute_unit", "?"), 0) + 1
        )
    row["min_ms"] = profile["execution_summary"]["estimated_inference_time"] / 1000
    row["layers"] = units
    row["time_share_by_type"] = sorted(
        ((k, round(v / total, 3)) for k, v in by_type.items()), key=lambda kv: -kv[1]
    )[:6]
    return row


def collect(wait: bool) -> None:
    state = load_state()
    runs = []
    for cell, entry in state.items():
        model_id, variant = cell.rsplit(".", 1)
        for precision, runtime, device in CELLS:
            for i, job_id in enumerate(
                entry.get(f"profile.{precision}.{runtime}.{device}", [])
            ):
                runs.append(
                    {
                        "model": model_id,
                        "variant": variant,
                        "precision": precision,
                        "runtime": runtime,
                        "device": device,
                        "repeat": i,
                        **profile_row(job_id, wait),
                    }
                )
    result = {
        "qai_hub": str(hub.__version__),
        "devices": DEVICES,
        "equivalence": {
            cell: {
                k: entry[k] for k in ("max_abs_diff_probs", "top1_same") if k in entry
            }
            for cell, entry in state.items()
            if cell.endswith(".conv2d")
        },
        "options": {cell: entry.get("options") for cell, entry in state.items()},
        "compile_failed": {
            cell: {k: v for k, v in entry.items() if k.startswith("compile_failed")}
            for cell, entry in state.items()
        },
        "runs": runs,
    }
    OUT.write_text(json.dumps(result, indent=1))
    for model_id in MODELS:
        for precision, runtime, device in CELLS:
            cells = []
            for variant in VARIANTS:
                times = sorted(
                    r["min_ms"]
                    for r in runs
                    if (
                        r["model"],
                        r["variant"],
                        r["precision"],
                        r["runtime"],
                        r["device"],
                    )
                    == (model_id, variant, precision, runtime, device)
                    and "min_ms" in r
                )
                cells.append(f"{variant} {[round(t, 2) for t in times]}")
            print(
                f"{model_id:15s} {precision:5s} {runtime:8s} {device}: "
                + "   ".join(cells)
            )
    print({k: v for k, v in result["compile_failed"].items() if v})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["submit", "collect"])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.stage == "submit":
        submit()
    else:
        collect(args.wait)
