"""Stock vs `VideoResNetAs2d` on the clip bundled with qai_hub_models, for all three classifiers.

Prints the top-5 Kinetics-400 classes of both models and the largest probability difference.
Writes results/raw/qaihm_video_check.json.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import torch
from qai_hub_models.datasets.kinetics400.video_utils import (
    preprocess_video_kinetics_400,
    read_video_per_second,
)
from qai_hub_models.models.templates.video_classifier.model import INPUT_VIDEO_PATH
from qai_hub_models.utils.labels import get_class_names

from edgebench.hub.conv3d_as_conv2d import VideoResNetAs2d

MODELS = ("resnet_2plus1d", "resnet_mixed", "resnet_3d")
OUT = Path("results/raw/qaihm_video_check.json")


def main() -> None:
    labels = get_class_names("kinetics400")
    video = preprocess_video_kinetics_400(
        read_video_per_second(str(INPUT_VIDEO_PATH.fetch()))
    )
    clip = video[None, :, :16]
    results = {}
    for model_id in MODELS:
        stock = (
            importlib.import_module(f"qai_hub_models.models.{model_id}")
            .Model.from_pretrained()
            .eval()
        )
        rewritten = (
            importlib.import_module(f"qai_hub_models.models.{model_id}")
            .Model.from_pretrained()
            .eval()
        )
        rewritten.model = VideoResNetAs2d(rewritten.model)
        with torch.no_grad():
            p_stock, p_new = stock(clip)[0], rewritten(clip)[0]
        top = [p.topk(5).indices.tolist() for p in (p_stock, p_new)]
        results[model_id] = {
            "top5_stock": [labels[i] for i in top[0]],
            "top5_rewritten": [labels[i] for i in top[1]],
            "max_abs_prob_diff": float((p_stock - p_new).abs().max()),
        }
        print(model_id, results[model_id])
    OUT.write_text(
        json.dumps({"clip_shape": list(clip.shape), "models": results}, indent=1)
    )


if __name__ == "__main__":
    main()
