"""Single-op models: is a rank-5 PAD / ADD slow on the TFLite path, independent of any network?

On Galaxy S25 the stock ResNet-(2+1)D TFLite profile (results/raw/qc_video2d_stock_tflite_profile.json)
spends 98 ms in one PAD of a (1, 16, 56, 56, 64) tensor. Each model below is that one op and nothing
else, on the same data laid out either as a 5-D NDHWC tensor or as a 4-D NHWC tensor with D folded
into N, so the bytes moved are identical. Inputs and outputs are forced channel-last so the compiled
graph contains no layout transposes.

Usage (in .venv-qaihm):  python -m edgebench.hub.qc_rank5_ops submit|collect [--wait]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import qai_hub as hub
import torch
import torch.nn.functional as F
from torch import nn

STATE = Path("results/raw/qc_rank5_ops_state.json")
OUT = Path("results/raw/qc_rank5_ops.json")
DEVICES = {"S25": "Samsung Galaxy S25 (Family)", "S24": "Samsung Galaxy S24 (Family)"}
RUNTIMES = ("tflite", "qnn_dlc")
N_PROFILE = 3
# (N, C, D, H, W) of the input to the first strided (1, 3, 3) conv of r2plus1d_18 layer2.
N, C, D, H, W = 1, 64, 16, 56, 56


class Pad(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (1, 1, 1, 1))


class Add(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


SHAPES = {5: (N, C, D, H, W), 4: (N * D, C, H, W)}
OPS: dict[str, tuple[type[nn.Module], tuple[str, ...]]] = {
    "pad": (Pad, ("x",)),
    "add": (Add, ("a", "b")),
}


def options(runtime: str, inputs: tuple[str, ...]) -> str:
    names = ",".join(inputs)
    return f"--target_runtime {runtime} --force_channel_last_input {names} --force_channel_last_output output_0"


def load_state() -> dict[str, Any]:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict[str, Any]) -> None:
    STATE.write_text(json.dumps(state, indent=1))


def submit() -> None:
    state = load_state()
    for op, (cls, inputs) in OPS.items():
        for rank, shape in SHAPES.items():
            entry = state.setdefault(f"{op}{rank}d", {})
            if "model_id" not in entry:
                example = tuple(torch.rand(shape) for _ in inputs)
                path = Path(f"artifacts/qc_rank5_{op}{rank}d.pt")
                torch.jit.save(torch.jit.trace(cls().eval(), example), str(path))
                entry["model_id"] = hub.upload_model(
                    str(path), name=f"edgebench {op} rank{rank}"
                ).model_id
                save_state(state)
            for runtime in RUNTIMES:
                for dev, device in DEVICES.items():
                    key = f"compile.{runtime}.{dev}"
                    if key in entry:
                        continue
                    entry[key] = hub.submit_compile_job(
                        model=hub.get_model(entry["model_id"]),
                        device=hub.Device(device),
                        input_specs=dict.fromkeys(inputs, (shape, "float32")),
                        options=options(runtime, inputs),
                        name=f"edgebench {op} rank{rank} {runtime} {dev}",
                    ).job_id
                    save_state(state)
    for cell, entry in state.items():
        for runtime in RUNTIMES:
            for dev, device in DEVICES.items():
                key = f"{runtime}.{dev}"
                if f"profile.{key}" in entry or f"compile_failed.{key}" in entry:
                    continue
                job = hub.get_job(entry[f"compile.{key}"])
                compiled = job.get_target_model()
                if compiled is None:
                    entry[f"compile_failed.{key}"] = (job.get_status().message or "")[
                        :400
                    ]
                    print(
                        "COMPILE FAILED",
                        cell,
                        key,
                        entry[f"compile_failed.{key}"][:200],
                    )
                else:
                    entry[f"profile.{key}"] = [
                        hub.submit_profile_job(
                            model=compiled,
                            device=hub.Device(device),
                            name=f"edgebench {cell} {key} #{i}",
                        ).job_id
                        for i in range(N_PROFILE)
                    ]
                save_state(state)
    print("SUBMIT_DONE")


def collect(wait: bool) -> None:
    state = load_state()
    runs = []
    for cell, entry in state.items():
        for runtime in RUNTIMES:
            for dev in DEVICES:
                for i, job_id in enumerate(entry.get(f"profile.{runtime}.{dev}", [])):
                    job = hub.get_job(job_id)
                    if wait:
                        job.wait()
                    status = job.get_status()
                    row: dict[str, Any] = {
                        "cell": cell,
                        "runtime": runtime,
                        "device": dev,
                        "repeat": i,
                        "job_id": job_id,
                        "status": status.code,
                    }
                    if status.success:
                        profile = job.download_profile()
                        row["min_ms"] = (
                            profile["execution_summary"]["estimated_inference_time"]
                            / 1000
                        )
                        row["layers"] = [
                            (
                                layer.get("type"),
                                layer.get("compute_unit"),
                                layer.get("execution_time", 0) / 1000,
                            )
                            for layer in profile.get("execution_detail", [])
                        ]
                    runs.append(row)
    OUT.write_text(
        json.dumps(
            {"devices": DEVICES, "shapes": SHAPES, "state": state, "runs": runs},
            indent=1,
        )
    )
    for cell in state:
        for runtime in RUNTIMES:
            for dev in DEVICES:
                rows = [
                    r
                    for r in runs
                    if (r["cell"], r["runtime"], r["device"]) == (cell, runtime, dev)
                    and "min_ms" in r
                ]
                totals = sorted(round(r["min_ms"], 3) for r in rows)
                layers = rows[0]["layers"] if rows else []
                print(f"{cell:6s} {runtime:8s} {dev} total {totals}  layers {layers}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["submit", "collect"])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.stage == "submit":
        submit()
    else:
        collect(args.wait)
