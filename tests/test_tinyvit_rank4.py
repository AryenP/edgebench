import pytest
import torch

tiny_vit_sam = pytest.importorskip("mobile_sam.modeling.tiny_vit_sam")

from edgebench.hub.tinyvit_rank4 import patch_tinyvit, window_partition, window_reverse  # noqa: E402


@pytest.mark.parametrize(
    ("height", "width", "window"), [(14, 14, 7), (21, 14, 7), (16, 16, 7), (64, 64, 14)]
)
def test_partition_matches_rank6_view(height: int, width: int, window: int) -> None:
    x = torch.randn(2, height, width, 5)
    pad_b, pad_r = (-height) % window, (-width) % window
    x = torch.nn.functional.pad(x, (0, 0, 0, pad_r, 0, pad_b))
    b, ph, pw, c = x.shape
    nh, nw = ph // window, pw // window
    expected = (
        x.view(b, nh, window, nw, window, c)
        .transpose(2, 3)
        .reshape(b * nh * nw, window * window, c)
    )
    windows = window_partition(x, window)
    assert torch.equal(windows, expected)
    assert torch.equal(window_reverse(windows, window, b, ph, pw), x)


@pytest.mark.parametrize(
    ("resolution", "window"),
    [((14, 14), 7), ((16, 16), 7), ((7, 7), 7), ((32, 24), 14)],
)
@pytest.mark.parametrize(
    ("windows", "mlp_on_map"),
    [(True, False), (False, True), (True, True), (False, False)],
)
def test_block_matches_source(
    resolution: tuple[int, int], window: int, windows: bool, mlp_on_map: bool
) -> None:
    torch.manual_seed(0)
    block = tiny_vit_sam.TinyViTBlock(
        dim=40, input_resolution=resolution, num_heads=2, window_size=window
    ).eval()
    x = torch.randn(2, resolution[0] * resolution[1], 40)
    with torch.no_grad():
        expected = block(x)
        actual = patch_tinyvit(block, windows=windows, mlp_on_map=mlp_on_map)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_patch_reaches_every_block() -> None:
    encoder = tiny_vit_sam.TinyViT(
        img_size=224,
        embed_dims=[16, 32, 40, 64],
        depths=[1, 1, 2, 1],
        num_heads=[1, 2, 2, 4],
        window_sizes=[7, 7, 14, 7],
    )
    blocks = [m for m in encoder.modules() if isinstance(m, tiny_vit_sam.TinyViTBlock)]
    patch_tinyvit(encoder)
    assert blocks
    assert all(
        b.forward.__func__.__module__ == "edgebench.hub.tinyvit_rank4" for b in blocks
    )
