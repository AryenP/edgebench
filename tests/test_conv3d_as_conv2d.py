from collections.abc import Callable

import pytest
import torch
import torchvision.models.video as tvv
from torch import nn

from edgebench.hub.conv3d_as_conv2d import (
    Conv3dAsConv2d,
    VideoResNetAs2d,
    replace_conv3d,
)

# (kernel, stride, padding, bias): every Conv3d shape in r3d_18 / mc3_18 / r2plus1d_18, plus bias.
CONV_CASES = [
    ((1, 7, 7), (1, 2, 2), (0, 3, 3), False),
    ((3, 7, 7), (1, 2, 2), (1, 3, 3), False),
    ((1, 3, 3), (1, 1, 1), (0, 1, 1), False),
    ((1, 3, 3), (1, 2, 2), (0, 1, 1), False),
    ((3, 1, 1), (1, 1, 1), (1, 0, 0), False),
    ((3, 1, 1), (2, 1, 1), (1, 0, 0), False),
    ((3, 3, 3), (1, 1, 1), (1, 1, 1), False),
    ((3, 3, 3), (2, 2, 2), (1, 1, 1), False),
    ((1, 1, 1), (2, 2, 2), (0, 0, 0), False),
    ((5, 3, 3), (2, 1, 1), (2, 1, 1), True),
]


@pytest.mark.parametrize(("kernel", "stride", "padding", "bias"), CONV_CASES)
@pytest.mark.parametrize("frames", [1, 2, 7, 16])
def test_conv_matches_conv3d(
    kernel: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    bias: bool,
    frames: int,
) -> None:
    torch.manual_seed(0)
    conv = nn.Conv3d(5, 6, kernel, stride, padding, bias=bias).double()
    x = torch.randn(1, 5, frames, 12, 10, dtype=torch.double)
    expected = conv(x)[0].transpose(0, 1)
    actual = Conv3dAsConv2d(conv).double()(x[0].transpose(0, 1))
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "conv",
    [
        nn.Conv3d(4, 4, 3, padding=1, groups=2),
        nn.Conv3d(4, 4, 3, padding=2, dilation=2),
        nn.Conv3d(4, 4, 3, padding=(0, 1, 1)),
        nn.Conv3d(4, 4, (2, 1, 1), padding=(1, 0, 0)),
    ],
)
def test_unsupported_conv_is_rejected(conv: nn.Conv3d) -> None:
    with pytest.raises(ValueError, match=r"supported|temporal padding"):
        Conv3dAsConv2d(conv)


def _randomize_batchnorm(net: nn.Module) -> None:
    # Fresh BatchNorm has mean 0 / var 1, which would hide a wrong statistics copy.
    for m in net.modules():
        if isinstance(m, nn.BatchNorm3d):
            nn.init.uniform_(m.running_mean, -0.5, 0.5)
            nn.init.uniform_(m.running_var, 0.5, 1.5)
            nn.init.uniform_(m.weight, 0.5, 1.5)
            nn.init.uniform_(m.bias, -0.5, 0.5)


@pytest.mark.parametrize("builder", [tvv.r3d_18, tvv.mc3_18, tvv.r2plus1d_18])
@pytest.mark.parametrize("frames", [8, 16])
def test_video_resnet_matches_source(
    builder: Callable[..., nn.Module], frames: int
) -> None:
    torch.manual_seed(0)
    net = builder(weights=None, num_classes=11).double().eval()
    _randomize_batchnorm(net)
    x = torch.randn(1, 3, frames, 64, 64, dtype=torch.double)
    with torch.no_grad():
        expected = net(x)
        actual = VideoResNetAs2d(net)(x)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_no_3d_layers_remain() -> None:
    net = VideoResNetAs2d(tvv.r3d_18(weights=None))
    assert not [
        m for m in net.features.modules() if isinstance(m, nn.Conv3d | nn.BatchNorm3d)
    ]


def test_replace_keeps_parameter_count() -> None:
    net = tvv.mc3_18(weights=None)
    before = sum(p.numel() for p in net.parameters())
    replace_conv3d(net)
    assert sum(p.numel() for p in net.parameters()) == before


def test_batch_larger_than_one_is_rejected() -> None:
    net = VideoResNetAs2d(tvv.r2plus1d_18(weights=None)).eval()
    with pytest.raises(ValueError, match="batch size must be 1"):
        net(torch.zeros(2, 3, 8, 32, 32))
