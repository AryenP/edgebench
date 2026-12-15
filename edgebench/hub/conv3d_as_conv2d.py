"""Run a batch-1 video ResNet with 4-D tensors only: every Conv3d becomes one Conv2d.

Activations are kept as (T, C, H, W), so the frame axis is the batch axis and a spatial
kernel needs no change. A temporal kernel of size kt reads kt neighbouring frames; those are
taken by shifting along the batch axis and stacked on channels, so the whole Conv3d is

    Conv3d(C_in, C_out, (kt, kh, kw))  ==  Conv2d(kt * C_in, C_out, (kh, kw))

with the same weights, reshaped. Nothing is retrained.
"""

from __future__ import annotations

import torch
from torch import nn


class Conv3dAsConv2d(nn.Module):
    """A Conv3d applied to a (T, C, H, W) tensor through a single Conv2d.

    Parameters
    ----------
    conv
        The Conv3d to replace. It must be ungrouped and undilated, and its temporal padding
        must be "same" (padding[0] == kernel_size[0] // 2 with an odd temporal kernel).
    """

    def __init__(self, conv: nn.Conv3d) -> None:
        super().__init__()
        kt, kh, kw = conv.kernel_size
        if (
            conv.groups != 1
            or conv.dilation != (1, 1, 1)
            or conv.padding_mode != "zeros"
        ):
            raise ValueError(
                "only ungrouped, undilated, zero-padded Conv3d is supported"
            )
        if kt % 2 != 1 or conv.padding[0] != kt // 2:
            raise ValueError(
                "temporal padding must be kernel_size[0] // 2 with an odd kernel"
            )
        self.kt = kt
        self.temporal_stride = conv.stride[0]
        self.conv = nn.Conv2d(
            kt * conv.in_channels,
            conv.out_channels,
            (kh, kw),
            conv.stride[1:],
            conv.padding[1:],
            bias=conv.bias is not None,
        )
        # (out, in, kt, kh, kw) -> (out, kt * in, kh, kw), tap-major to match forward().
        weight = conv.weight.detach().permute(0, 2, 1, 3, 4)
        self.conv.weight = nn.Parameter(
            weight.reshape(conv.out_channels, -1, kh, kw).clone()
        )
        if conv.bias is not None:
            self.conv.bias = nn.Parameter(conv.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the convolution.

        Parameters
        ----------
        x
            Frames as a (T, C, H, W) tensor.

        Returns
        -------
        torch.Tensor
            (T_out, C_out, H_out, W_out), equal to the Conv3d output with T moved to dim 0.
        """
        taps = []
        for i in range(self.kt):
            offset = i - self.kt // 2
            if offset < 0:
                tap = torch.cat([torch.zeros_like(x[:-offset]), x[:offset]])
            elif offset > 0:
                tap = torch.cat([x[offset:], torch.zeros_like(x[:offset])])
            else:
                tap = x
            taps.append(
                tap[:: self.temporal_stride] if self.temporal_stride > 1 else tap
            )
        return self.conv(taps[0] if self.kt == 1 else torch.cat(taps, dim=1))


def replace_conv3d(module: nn.Module) -> nn.Module:
    """Replace every Conv3d and BatchNorm3d below `module`, in place.

    Parameters
    ----------
    module
        Root of the subtree to rewrite. It must afterwards be fed (T, C, H, W) tensors.

    Returns
    -------
    nn.Module
        The same `module`.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d):
            setattr(module, name, Conv3dAsConv2d(child))
        elif isinstance(child, nn.BatchNorm3d):
            state = child.state_dict()
            # load_state_dict casts to the target's dtype, so build the target to match first.
            like = next(
                (v for v in state.values() if v.is_floating_point()), torch.empty(0)
            )
            bn = nn.BatchNorm2d(
                child.num_features,
                child.eps,
                child.momentum,
                child.affine,
                child.track_running_stats,
                device=like.device,
                dtype=like.dtype,
            )
            bn.load_state_dict(state)
            setattr(module, name, bn.train(child.training))
        else:
            replace_conv3d(child)
    return module


class VideoResNetAs2d(nn.Module):
    """torchvision `VideoResNet` (r3d_18, mc3_18, r2plus1d_18) rewritten with `replace_conv3d`.

    Parameters
    ----------
    net
        The source network. Its layers are reused and modified in place.
    """

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.features = replace_conv3d(
            nn.Sequential(net.stem, net.layer1, net.layer2, net.layer3, net.layer4)
        )
        self.avgpool = net.avgpool
        self.fc = net.fc

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """Classify one clip.

        Parameters
        ----------
        video
            A (1, C, T, H, W) clip, as the source network expects.

        Returns
        -------
        torch.Tensor
            (1, num_classes) logits.
        """
        if video.shape[0] != 1:
            raise ValueError(
                "the frame axis is used as the batch axis, so batch size must be 1"
            )
        x = self.features(video[0].transpose(0, 1))
        x = self.avgpool(x.transpose(0, 1).unsqueeze(0))
        return self.fc(x.flatten(1))
