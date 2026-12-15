"""On-device output check: stock vs `VideoResNetAs2d`, float TFLite, Galaxy S25 and S24.

Runs the TFLite models compiled by qc_video_matrix.py on three 16-frame clips of the video
bundled with qai_hub_models and compares the class probabilities with each other and with the
float32 PyTorch reference.

Usage (in .venv-qaihm):  python -m edgebench.hub.qc_video_ondevice submit|collect [--wait]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import qai_hub as hub
import torch
from qai_hub_models.datasets.kinetics400.video_utils import (
    preprocess_video_kinetics_400,
    read_video_per_second,
)
from qai_hub_models.models.templates.video_classifier.model import INPUT_VIDEO_PATH

from edgebench.hub.qc_video_matrix import DEVICES, MODELS, VARIANTS, build
from edgebench.hub.qc_video_matrix import STATE as MATRIX_STATE

STATE = Path("results/raw/qc_video_ondevice_state.json")
OUT = Path("results/raw/qc_video_ondevice.json")
ON_DEVICES = ("S25", "S24")
N_FRAMES = 16
N_CLIPS = 3


def clips() -> list[np.ndarray]:
    video = preprocess_video_kinetics_400(
        read_video_per_second(str(INPUT_VIDEO_PATH.fetch()))
    )
    if video.shape[1] < N_CLIPS * N_FRAMES:
        raise RuntimeError(f"bundled video has only {video.shape[1]} frames")
    return [
        video[None, :, i * N_FRAMES : (i + 1) * N_FRAMES].numpy()
        for i in range(N_CLIPS)
    ]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def submit() -> None:
    matrix, state = load(MATRIX_STATE), load(STATE)
    data = clips()
    for dev in ON_DEVICES:
        for model_id in MODELS:
            for variant in VARIANTS:
                key = f"{model_id}.{variant}.{dev}"
                if key in state:
                    continue
                compile_job = hub.get_job(
                    matrix[f"{model_id}.{variant}"][f"compile.float.TFLITE.{dev}"]
                )
                ((name, (shape, _)),) = compile_job.get_target_shapes().items()
                # --force_channel_last_input: the compiled model takes (N, T, H, W, C).
                inputs = (
                    [np.ascontiguousarray(x.transpose(0, 2, 3, 4, 1)) for x in data]
                    if shape[-1] == 3
                    else data
                )
                state[key] = hub.submit_inference_job(
                    model=compile_job.get_target_model(),
                    device=hub.Device(DEVICES[dev]),
                    inputs={name: inputs},
                    name=f"edgebench qaihm {model_id} {variant} float TFLITE {dev} outputs",
                ).job_id
                STATE.write_text(json.dumps(state, indent=1))
                print("inference", key, state[key])


def compare(
    stock: np.ndarray, rewritten: np.ndarray, reference: np.ndarray
) -> dict[str, Any]:
    # A top-5 mismatch is recorded with the float32 gap between ranks 5 and 6, to tell a
    # near-tie flipped by fp16 rounding from a real disagreement.
    top5_mismatch = [
        {
            "clip": i,
            "reference_gap_rank5_rank6": float(r[r.argsort()[-5]] - r[r.argsort()[-6]]),
        }
        for i, (a, b, r) in enumerate(zip(stock, rewritten, reference, strict=True))
        if set(a.argsort()[-5:]) != set(b.argsort()[-5:])
    ]
    return {
        "top1_same_device": bool((stock.argmax(1) == rewritten.argmax(1)).all()),
        "top5_same_device": not top5_mismatch,
        "top5_mismatch_clips": top5_mismatch,
        "max_abs_diff_device_stock_vs_rewritten": float(
            np.abs(stock - rewritten).max()
        ),
        "max_abs_diff_vs_cpu_fp32": {
            "stock": float(np.abs(stock - reference).max()),
            "conv2d": float(np.abs(rewritten - reference).max()),
        },
        "top1_same_as_cpu": {
            "stock": bool((stock.argmax(1) == reference.argmax(1)).all()),
            "conv2d": bool((rewritten.argmax(1) == reference.argmax(1)).all()),
        },
    }


def collect(wait: bool) -> None:
    state, data = load(STATE), clips()
    results: dict[str, Any] = {}
    for model_id in MODELS:
        with torch.no_grad():
            reference = np.concatenate(
                [build(model_id, "stock")(torch.from_numpy(x)).numpy() for x in data]
            )
        for dev in ON_DEVICES:
            jobs = {
                v: hub.get_job(state[f"{model_id}.{v}.{dev}"])
                for v in VARIANTS
                if f"{model_id}.{v}.{dev}" in state
            }
            if len(jobs) < len(VARIANTS):
                continue
            if wait:
                for job in jobs.values():
                    job.wait()
            if not all(job.get_status().success for job in jobs.values()):
                print(
                    model_id, dev, {v: job.get_status().code for v, job in jobs.items()}
                )
                continue
            probs = {
                v: np.concatenate(next(iter(job.download_output_data().values())))
                for v, job in jobs.items()
            }
            row = compare(probs["stock"], probs["conv2d"], reference)
            row["jobs"] = {v: job.job_id for v, job in jobs.items()}
            results.setdefault(dev, {})[model_id] = row
            print(model_id, dev, row)
    OUT.write_text(
        json.dumps(
            {
                "devices": {d: DEVICES[d] for d in results},
                "clips": N_CLIPS,
                "results": results,
            },
            indent=1,
        )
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
