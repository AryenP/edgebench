"""Re-quantize the video classifiers on Kinetics-400 clips instead of the 8 bundled-video clips.

qc_video_matrix.py calibrated w8a8 on 8 clips cut from the one video bundled with the models, which
is enough for latency. For accuracy, this calibrates stock and rewritten models on the same 100
views of Kinetics-400 validation part 0, one view from each of 100 videos that are not in the
evaluation sample (qai_hub_models' eval_order with seed 0), then compiles for TFLite on Galaxy S25
with the package's options and profiles each model three times.

Usage (in .venv-qaihm):  python -m edgebench.hub.qc_video_kinetics_quant submit|collect [--wait]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import qai_hub as hub
from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.datasets.kinetics400 import Kinetics400Dataset
from qai_hub_models.utils.base_dataset import DatasetSplit

from edgebench.hub.qc_video_matrix import DEVICES, MODELS, VARIANTS, build
from edgebench.hub.qc_video_matrix import STATE as MATRIX_STATE

STATE = Path("results/raw/qc_video_kinetics_quant_state.json")
OUT = Path("results/raw/qc_video_kinetics_quant.json")
N_CALIBRATION = 100
EVAL_SAMPLES, EVAL_PER_JOB, EVAL_SEED = 500, 250, 0
N_PROFILE = 3


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def calibration_views(input_spec: Any) -> tuple[list[np.ndarray], list[int]]:
    """One view (the middle clip) from each of the first N_CALIBRATION videos outside the eval sample."""
    dataset = Kinetics400Dataset(split=DatasetSplit.VAL, input_spec=input_spec)
    eval_videos = {
        i // dataset.num_views
        for i in dataset.eval_order(EVAL_SAMPLES, EVAL_PER_JOB, seed=EVAL_SEED)
    }
    videos = [v for v in range(dataset.num_videos) if v not in eval_videos][
        :N_CALIBRATION
    ]
    views = [
        dataset[v * dataset.num_views + dataset.num_views // 2][0].numpy()[None]
        for v in videos
    ]
    return views, videos


def submit() -> None:
    matrix, state = load(MATRIX_STATE), load(STATE)
    spec_model = build(MODELS[0], "stock")
    name, spec = next(iter(spec_model.get_input_spec().items()))
    if "calibration_dataset" not in state:
        views, videos = calibration_views(spec_model.get_input_spec())
        state["calibration_videos"] = videos
        state["calibration_dataset"] = hub.upload_dataset(
            {name: views}, name="edgebench kinetics400 val calibration"
        ).dataset_id
        STATE.write_text(json.dumps(state, indent=1))
    calibration = hub.get_dataset(state["calibration_dataset"])
    for model_id in MODELS:
        for variant in VARIANTS:
            cell = f"{model_id}.{variant}"
            entry = state.setdefault(cell, {})
            if "quantize" not in entry:
                onnx_model = hub.get_job(matrix[cell]["onnx"]).get_target_model()
                entry["quantize"] = hub.submit_quantize_job(
                    model=onnx_model,
                    calibration_data=calibration,
                    weights_dtype=hub.QuantizeDtype.INT8,
                    activations_dtype=hub.QuantizeDtype.INT8,
                    name=f"edgebench qaihm {cell} w8a8 kinetics calibration",
                ).job_id
                STATE.write_text(json.dumps(state, indent=1))
            if "compile" not in entry:
                quantized = hub.get_job(entry["quantize"]).get_target_model()
                if quantized is None:
                    raise RuntimeError(f"quantize failed for {cell}")
                model = build(model_id, variant)
                entry["compile"] = hub.submit_compile_job(
                    model=quantized,
                    device=hub.Device(DEVICES["S25"]),
                    input_specs={name: (tuple(spec.shape), spec.dtype)},
                    options=model.get_hub_compile_options(
                        TargetRuntime.TFLITE, Precision.parse("w8a8")
                    ),
                    name=f"edgebench qaihm {cell} w8a8k TFLITE S25",
                ).job_id
                STATE.write_text(json.dumps(state, indent=1))
            if "profile" not in entry:
                compiled = hub.get_job(entry["compile"]).get_target_model()
                if compiled is None:
                    raise RuntimeError(f"compile failed for {cell}")
                entry["hub_model"] = compiled.model_id
                entry["profile"] = [
                    hub.submit_profile_job(
                        model=compiled,
                        device=hub.Device(DEVICES["S25"]),
                        name=f"edgebench {cell} w8a8k #{i}",
                    ).job_id
                    for i in range(N_PROFILE)
                ]
                STATE.write_text(json.dumps(state, indent=1))
            print(cell, entry)
    print("SUBMIT_DONE")


def collect(wait: bool) -> None:
    state = load(STATE)
    out: dict[str, Any] = {
        "calibration_videos": state.get("calibration_videos"),
        "calibration_dataset": state.get("calibration_dataset"),
        "models": {},
    }
    for model_id in MODELS:
        for variant in VARIANTS:
            entry = state.get(f"{model_id}.{variant}", {})
            times = []
            for job_id in entry.get("profile", []):
                job = hub.get_job(job_id)
                if wait:
                    job.wait()
                if job.get_status().success:
                    times.append(
                        job.download_profile()["execution_summary"][
                            "estimated_inference_time"
                        ]
                        / 1000
                    )
            out["models"].setdefault(model_id, {})[variant] = {
                **{
                    k: entry[k]
                    for k in ("quantize", "compile", "hub_model", "profile")
                    if k in entry
                },
                # estimated_inference_time is each job's fastest on-device run, as in qc_video_matrix.
                "min_ms_per_job": sorted(times),
                "median_ms": statistics.median(times) if times else None,
            }
            print(
                model_id,
                variant,
                sorted(round(t, 2) for t in times),
                entry.get("hub_model"),
            )
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["submit", "collect"])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.stage == "submit":
        submit()
    else:
        collect(args.wait)
