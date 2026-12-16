"""Single-op models: is a rank-5 PAD / ADD slow on the NPU, independent of any network?

On Galaxy S25 the stock ResNet-(2+1)D TFLite profile spends about 100 ms in one PAD of a
(1, 16, 56, 56, 64) tensor. Each model below is that one op and nothing else, on the same number
of elements laid out as:

    5d  (1, 64, 16, 56, 56)   the rank-5 tensor
    4d  (16, 64, 56, 56)      D folded into N
    4c  (1, 1024, 56, 56)     D folded into C (batch 1)

Inputs and outputs are forced channel-last so the compiled graph contains no layout transposes.
`tflite_npu` profiles the TFLite model with `--compute_unit npu`, for when the delegate would
otherwise place the op on the GPU; `tflite_cpu` with `--compute_unit cpu`, as a reference.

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
DEVICES = {
    "S25": "Samsung Galaxy S25 (Family)",
    "S24": "Samsung Galaxy S24 (Family)",
    "S23": "Samsung Galaxy S23 (Family)",
}
N_PROFILE = 3
# (N, C, D, H, W) of the input to the first strided (1, 3, 3) conv of r2plus1d_18 layer2.
N, C, D, H, W = 1, 64, 16, 56, 56
LAYOUTS = {"5d": (N, C, D, H, W), "4d": (N * D, C, H, W), "4c": (N, C * D, H, W)}
# profile kind -> (compiled runtime, profile options)
PROFILES = {
    "tflite": ("tflite", ""),
    "qnn_dlc": ("qnn_dlc", ""),
    "tflite_npu": ("tflite", "--compute_unit npu"),
    "tflite_cpu": ("tflite", "--compute_unit cpu"),
}


class Pad(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (1, 1, 1, 1))


class Add(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


OPS: dict[str, tuple[type[nn.Module], tuple[str, ...]]] = {
    "pad": (Pad, ("x",)),
    "add": (Add, ("a", "b")),
}
# (cell, profile kind, device): the original grid, plus batch-1 and NPU-only rank-4 controls on S25.
RUNS = [
    (f"{op}{layout}", kind, dev)
    for op in ("pad", "add")
    for layout in ("5d", "4d")
    for kind in ("tflite", "qnn_dlc")
    for dev in DEVICES
] + [
    ("pad4c", "tflite", "S25"),
    ("pad4c", "qnn_dlc", "S25"),
    ("pad4d", "tflite_npu", "S25"),
    ("pad4c", "tflite_npu", "S25"),
    ("pad5d", "tflite_cpu", "S25"),
]


def options(runtime: str, inputs: tuple[str, ...]) -> str:
    names = ",".join(inputs)
    return f"--target_runtime {runtime} --force_channel_last_input {names} --force_channel_last_output output_0"


def load_state() -> dict[str, Any]:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict[str, Any]) -> None:
    STATE.write_text(json.dumps(state, indent=1))


def submit() -> None:
    state = load_state()
    for cell, kind, dev in RUNS:
        op, layout = cell[:3], cell[3:]
        cls, inputs = OPS[op]
        shape = LAYOUTS[layout]
        entry = state.setdefault(cell, {})
        if "model_id" not in entry:
            example = tuple(torch.rand(shape) for _ in inputs)
            path = Path(f"artifacts/qc_rank5_{cell}.pt")
            torch.jit.save(torch.jit.trace(cls().eval(), example), str(path))
            entry["model_id"] = hub.upload_model(
                str(path), name=f"edgebench {op} {layout}"
            ).model_id
            save_state(state)
        runtime, _ = PROFILES[kind]
        key = f"compile.{runtime}.{dev}"
        if key not in entry:
            entry[key] = hub.submit_compile_job(
                model=hub.get_model(entry["model_id"]),
                device=hub.Device(DEVICES[dev]),
                input_specs=dict.fromkeys(inputs, (shape, "float32")),
                options=options(runtime, inputs),
                name=f"edgebench {op} {layout} {runtime} {dev}",
            ).job_id
            save_state(state)
    for cell, kind, dev in RUNS:
        entry = state[cell]
        runtime, profile_options = PROFILES[kind]
        if (
            f"profile.{kind}.{dev}" in entry
            or f"compile_failed.{runtime}.{dev}" in entry
        ):
            continue
        job = hub.get_job(entry[f"compile.{runtime}.{dev}"])
        compiled = job.get_target_model()
        if compiled is None:
            entry[f"compile_failed.{runtime}.{dev}"] = (job.get_status().message or "")[
                :400
            ]
            print(
                "COMPILE FAILED",
                cell,
                runtime,
                dev,
                entry[f"compile_failed.{runtime}.{dev}"][:200],
            )
        else:
            entry[f"profile.{kind}.{dev}"] = [
                hub.submit_profile_job(
                    model=compiled,
                    device=hub.Device(DEVICES[dev]),
                    options=profile_options,
                    name=f"edgebench {cell} {kind} {dev} #{i}",
                ).job_id
                for i in range(N_PROFILE)
            ]
        save_state(state)
    print("SUBMIT_DONE")


def collect(wait: bool) -> None:
    state = load_state()
    runs = []
    for cell, kind, dev in RUNS:
        for i, job_id in enumerate(
            state.get(cell, {}).get(f"profile.{kind}.{dev}", [])
        ):
            job = hub.get_job(job_id)
            if wait:
                job.wait()
            status = job.get_status()
            row: dict[str, Any] = {
                "cell": cell,
                "runtime": kind,
                "device": dev,
                "repeat": i,
                "job_id": job_id,
                "status": status.code,
            }
            if status.failure:
                row["message"] = (status.message or "")[:300]
            if status.success:
                profile = job.download_profile()
                row["min_ms"] = (
                    profile["execution_summary"]["estimated_inference_time"] / 1000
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
            {"devices": DEVICES, "layouts": LAYOUTS, "state": state, "runs": runs},
            indent=1,
        )
    )
    for cell, kind, dev in RUNS:
        rows = [
            r
            for r in runs
            if (r["cell"], r["runtime"], r["device"]) == (cell, kind, dev)
        ]
        done = [r for r in rows if "min_ms" in r]
        failed = {r["message"] for r in rows if "message" in r}
        layers = done[0]["layers"] if done else []
        print(
            f"{cell:6s} {kind:10s} {dev} total {sorted(round(r['min_ms'], 3) for r in done)}  layers {layers}"
            + (f"  FAILED {failed}" if failed else "")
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
