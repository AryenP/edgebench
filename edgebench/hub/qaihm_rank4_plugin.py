"""pytest plugin: run qai_hub_models' own video-classifier tests on `VideoResNetAs2d` models.

    pytest -p edgebench.hub.qaihm_rank4_plugin <site-packages>/qai_hub_models/models/resnet_3d/test.py

`KineticsClassifier.__init__` is wrapped so every classifier built from a torchvision VideoResNet
runs through `VideoResNetAs2d`. Session scope makes the patch precede the module-scoped
`cached_from_pretrained` fixture in each model's conftest.py; the test files are not modified.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from qai_hub_models.models.templates.video_classifier.model import KineticsClassifier
from torch import nn

from edgebench.hub.conv3d_as_conv2d import VideoResNetAs2d


@pytest.fixture(scope="session", autouse=True)
def _rank4_models() -> Iterator[None]:
    original = KineticsClassifier.__init__

    def patched(self: KineticsClassifier, model: nn.Module) -> None:
        original(self, VideoResNetAs2d(model))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(KineticsClassifier, "__init__", patched)
        yield
