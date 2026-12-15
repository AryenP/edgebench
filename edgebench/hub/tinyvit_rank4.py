"""TinyViT blocks (MobileSAM's image encoder) rearranged for rank-4 execution. Two independent options:

windows      `TinyViTBlock` partitions a (B, H, W, C) map into windows through a rank-6 view and
             transpose. Merging (B, nH) and (ws, C) gives the same partition with rank-4 tensors:

             (B, pH, pW, C) -> (B*nH, ws, nW, ws*C) -transpose(1, 2)-> (B*nH, nW, ws, ws*C) -> (B*nH*nW, ws*ws, C)

mlp_on_map   The block flattens the output of its depthwise `local_conv` to (B, L, C) and then runs
             the MLP. LayerNorm and both Linear layers act on the last axis only, so the MLP and its
             residual add can run on the (B, H, W, C) map, with the flatten moved after them.

Only data movement changes; values are the same.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from mobile_sam.modeling.tiny_vit_sam import TinyViTBlock
from torch import nn


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """(B, pH, pW, C) -> (B * nH * nW, window_size**2, C), windows in row-major order."""
    b, ph, pw, c = x.shape
    nh, nw = ph // window_size, pw // window_size
    x = x.reshape(b * nh, window_size, nw, window_size * c).transpose(1, 2)
    return x.reshape(b * nh * nw, window_size * window_size, c)


def window_reverse(
    x: torch.Tensor, window_size: int, b: int, ph: int, pw: int
) -> torch.Tensor:
    """Inverse of `window_partition`."""
    c = x.shape[-1]
    nh, nw = ph // window_size, pw // window_size
    x = x.reshape(b * nh, nw, window_size, window_size * c).transpose(1, 2)
    return x.reshape(b, ph, pw, c)


def tinyvit_block_forward(self: TinyViTBlock, x: torch.Tensor) -> torch.Tensor:
    """`TinyViTBlock.forward` with the options set by `patch_tinyvit`.

    Source: https://github.com/ChaoningZhang/MobileSAM/blob/34bbbfd/mobile_sam/modeling/tiny_vit_sam.py#L335
    """
    H, W = self.input_resolution
    B, L, C = x.shape
    ws = self.window_size
    res_x = x
    if ws == H and ws == W:
        x = self.attn(x)
    else:
        x = x.view(B, H, W, C)
        pad_b = (ws - H % ws) % ws
        pad_r = (ws - W % ws) % ws
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        pH, pW = H + pad_b, W + pad_r
        nH, nW = pH // ws, pW // ws
        if self.edgebench_windows_rank4:
            x = window_reverse(self.attn(window_partition(x, ws)), ws, B, pH, pW)
        else:
            x = (
                x.view(B, nH, ws, nW, ws, C)
                .transpose(2, 3)
                .reshape(B * nH * nW, ws * ws, C)
            )
            x = self.attn(x)
            x = x.view(B, nH, nW, ws, ws, C).transpose(2, 3).reshape(B, pH, pW, C)
        if pad_b > 0 or pad_r > 0:
            x = x[:, :H, :W].contiguous()
        x = x.view(B, L, C)

    x = res_x + self.drop_path(x)
    x = x.transpose(1, 2).reshape(B, C, H, W)
    x = self.local_conv(x)
    if self.edgebench_mlp_on_map:
        x = x.permute(0, 2, 3, 1)
        return (x + self.drop_path(self.mlp(x))).reshape(B, L, C)
    x = x.view(B, C, L).transpose(1, 2)
    return x + self.drop_path(self.mlp(x))


def patch_tinyvit(
    module: nn.Module, *, windows: bool = True, mlp_on_map: bool = False
) -> nn.Module:
    """Route every `TinyViTBlock` below `module` through `tinyvit_block_forward`, in place."""
    for block in module.modules():
        if isinstance(block, TinyViTBlock):
            block.edgebench_windows_rank4 = windows
            block.edgebench_mlp_on_map = mlp_on_map
            block.forward = types.MethodType(tinyvit_block_forward, block)
    return module
