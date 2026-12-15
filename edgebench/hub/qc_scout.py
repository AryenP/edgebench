"""Profile one qai_hub_models model on TFLite and show where the time goes.

Compiles the model with its own recipe (`get_hub_compile_options`), runs one profile job, downloads
the compiled model and the profile, and audits them with `tflite_op_audit` (time by op type and
rank, slowest ops). One profile job is enough to find a hotspot; a fix is then measured with
three jobs per cell like the other scripts.

Usage:  python -m edgebench.hub.qc_scout submit|collect MODEL_ID [--component NAME] [--device S25]
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import qai_hub as hub
import torch
from qai_hub_models import Precision, TargetRuntime

from edgebench.hub.tflite_op_audit import audit

STATE = Path("results/raw/qc_scout_state.json")
DEVICES = {"S25": "Samsung Galaxy S25 (Family)", "S24": "Samsung Galaxy S24 (Family)"}


def load_state() -> dict[str, Any]:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def build(model_id: str, component: str | None) -> Any:
    model = importlib.import_module(
        f"qai_hub_models.models.{model_id}"
    ).Model.from_pretrained()
    return (getattr(model, component) if component else model).eval()


def submit(model_id: str, component: str | None, device: str) -> None:
    state = load_state()
    key = f"{model_id}{'.' + component if component else ''}.{device}"
    if key in state:
        print("already submitted", key, state[key])
        return
    model = build(model_id, component)
    specs = {
        name: (tuple(spec.shape), spec.dtype)
        for name, spec in model.get_input_spec().items()
    }
    example = tuple(torch.rand(shape) for shape, _ in specs.values())
    path = Path(f"artifacts/qc_scout_{key}.pt")
    torch.jit.save(torch.jit.trace(model, example, check_trace=False), str(path))
    options = model.get_hub_compile_options(
        TargetRuntime.TFLITE, Precision.parse("float")
    )
    compile_job = hub.submit_compile_job(
        model=str(path),
        device=hub.Device(DEVICES[device]),
        input_specs=specs,
        options=options,
        name=f"edgebench scout {key} TFLITE",
    )
    target = compile_job.get_target_model()
    if target is None:
        state[key] = {
            "compile": compile_job.job_id,
            "compile_failed": (compile_job.get_status().message or "")[:400],
        }
    else:
        profile_job = hub.submit_profile_job(
            model=target,
            device=hub.Device(DEVICES[device]),
            name=f"edgebench scout {key} TFLITE",
        )
        state[key] = {
            "compile": compile_job.job_id,
            "profile": profile_job.job_id,
            "options": options,
        }
    STATE.write_text(json.dumps(state, indent=1))
    print(key, state[key])


def collect(model_id: str, component: str | None, device: str) -> None:
    key = f"{model_id}{'.' + component if component else ''}.{device}"
    entry = load_state()[key]
    job = hub.get_job(entry["profile"])
    job.wait()
    if not job.get_status().success:
        print(key, "profile failed:", job.get_status().message)
        return
    tflite = Path(f"artifacts/qc_scout_{key}.tflite")
    if not tflite.exists():
        hub.get_job(entry["compile"]).get_target_model().download(str(tflite))
    profile = job.download_profile()
    Path(f"results/raw/qc_scout_{key}_tflite_profile.json").write_text(
        json.dumps(profile)
    )
    result = audit(tflite, profile)
    result["estimated_inference_ms"] = (
        profile["execution_summary"]["estimated_inference_time"] / 1000
    )
    result["jobs"] = entry
    Path(f"results/raw/qc_scout_{key}_tflite_audit.json").write_text(
        json.dumps(result, indent=1)
    )
    print(key, f"{result['estimated_inference_ms']:.2f} ms")
    print(json.dumps(dict(list(result["ms_by_type_and_rank"].items())[:10])))
    for op in result["slowest_ops"][:8]:
        print(op)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["submit", "collect"])
    parser.add_argument("model_id")
    parser.add_argument("--component")
    parser.add_argument("--device", default="S25", choices=sorted(DEVICES))
    args = parser.parse_args()
    (submit if args.stage == "submit" else collect)(
        args.model_id, args.component, args.device
    )
