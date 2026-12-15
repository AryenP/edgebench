"""TinyViT window attention (MobileSAM's image encoder) with rank-4 tensors only.

`TinyViTBlock` partitions a (B, H, W, C) map into windows through a rank-6 view and transpose.
Merging (B, nH) and (ws, C) gives the same partition with rank-4 tensors:

    (B, pH, pW, C) -> (B*nH, ws, nW, ws*C) -transpose(1, 2)-> (B*nH, nW, ws, ws*C) -> (B*nH*nW, ws*ws, C)

and the reverse is the same steps backwards. Only data movement changes; values are identical.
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
    """`TinyViTBlock.forward` with the window partition and reverse done in rank 4.

    Source: https://github.com/ChaoningZhang/MobileSAM/blob/34bbbfd/mobile_sam/modeling/tiny_vit_sam.py#L335
    """
    H, W = self.input_resolution
    B, L, C = x.shape
    res_x = x
    if self.window_size == H and self.window_size == W:
        x = self.attn(x)
    else:
        x = x.view(B, H, W, C)
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        pH, pW = H + pad_b, W + pad_r
        x = window_partition(x, self.window_size)
        x = self.attn(x)
        x = window_reverse(x, self.window_size, B, pH, pW)
        if pad_b > 0 or pad_r > 0:
            x = x[:, :H, :W].contiguous()
        x = x.view(B, L, C)

    x = res_x + self.drop_path(x)
    x = x.transpose(1, 2).reshape(B, C, H, W)
    x = self.local_conv(x)
    x = x.view(B, C, L).transpose(1, 2)
    return x + self.drop_path(self.mlp(x))


def patch_tinyvit(module: nn.Module) -> nn.Module:
    """Route every `TinyViTBlock` below `module` through `tinyvit_block_forward`, in place."""
    for block in module.modules():
        if isinstance(block, TinyViTBlock):
            block.forward = types.MethodType(tinyvit_block_forward, block)
    return module
