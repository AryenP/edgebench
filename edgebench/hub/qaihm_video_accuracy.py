"""Collect the Kinetics-400 accuracies from the qai_hub_models evaluator logs written by
scripts/qaihm_video_accuracy.sh into results/raw/qc_video_accuracy.json.

Each log is one `qai-hub-models evaluate` run on a compiled w8a8 TFLite model (stock or
rewritten). The stock run also reports the fp32 PyTorch accuracy on the same samples.
The evaluator scores each video on the sum of its views' scores, so a sample is a view
and the accuracy is per video. Two calibrations are kept apart:
    bundled   the models qc_video_matrix.py timed (8 clips of the bundled video)
    kinetics  the models from qc_video_kinetics_quant.py (Kinetics-400 validation views)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from qai_hub_models.datasets.kinetics400 import Kinetics400Dataset
from qai_hub_models.utils.base_dataset import DatasetSplit

from edgebench.hub.qc_video_matrix import build

LOGS = Path("results/raw/logs")
OUT = Path("results/raw/qc_video_accuracy.json")
MODELS = ("resnet_2plus1d", "resnet_mixed", "resnet_3d")
CALIBRATIONS = {"bundled": "w8a8", "kinetics": "w8a8k"}
ACCURACY = re.compile(
    r"Cumulative (torch|on-device) accuracy on (\d+) samples: ([\d.]+)% \(Top 1\), ([\d.]+)% \(Top 5\)"
)


def views_per_video() -> int:
    """Views per video in the dataset the evaluator builds for these models' input spec."""
    spec = build(MODELS[0], "stock").get_input_spec()
    return Kinetics400Dataset(split=DatasetSplit.VAL, input_spec=spec).num_views


def parse(log: Path, views: int) -> dict[str, Any]:
    text = log.read_text(errors="ignore").replace("\r", "\n")
    out: dict[str, Any] = {
        "jobs": re.findall(r"Scheduled inference job \((\w+)\)", text)
    }
    # Each kind is printed after every job; the last line is the final cumulative accuracy.
    for kind, samples, top1, top5 in ACCURACY.findall(text):
        out["torch_fp32" if kind == "torch" else "device"] = {
            "samples": int(samples),
            "videos": int(samples) // views,
            "top1": float(top1),
            "top5": float(top5),
        }
    return out


def main() -> None:
    views = views_per_video()
    models: dict[str, Any] = {}
    for model_id in MODELS:
        for calibration, tag in CALIBRATIONS.items():
            for variant in ("stock", "conv2d"):
                log = LOGS / f"qaihm_eval_{model_id}_{variant}_{tag}_tflite_S25.log"
                result = parse(log, views) if log.exists() else {}
                if "device" in result:
                    models.setdefault(model_id, {}).setdefault(calibration, {})[
                        variant
                    ] = result
    OUT.write_text(
        json.dumps(
            {
                "evaluator": "qai-hub-models evaluate --runtime tflite --precision w8a8 --hub-model-id <compiled model>",
                "dataset": "Kinetics-400, part 0 of the validation split (qai_hub_models Kinetics400Dataset)",
                "views_per_video": views,
                "seed": 0,
                "device": "Samsung Galaxy S25 (Family)",
                "models": models,
            },
            indent=1,
        )
    )
    for model_id, calibrations in models.items():
        for calibration, variants in calibrations.items():
            for variant, r in variants.items():
                print(model_id, calibration, variant, r.get("torch_fp32"), r["device"])


if __name__ == "__main__":
    main()
