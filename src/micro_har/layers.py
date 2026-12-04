"""Building blocks of NanoHAR.

Tensor layout everywhere: (batch, maps, time, sensors). Temporal kernels are (k x 1), so the same
weights apply to every sensor channel; only SensorFusion has sensor-specific weights.
Convolutions followed by BatchNorm carry no bias (BN absorbs it when folded for deployment).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Shortcut(nn.Sequential):
    """Residual path: a strided 1x1 conv and BN that match the main path's (stride, maps)."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__(nn.Conv2d(c_in, c_out, 1, (stride, 1), bias=False), nn.BatchNorm2d(c_out))


def activation(kind: str) -> nn.Module:
    """"relu", "leaky" (slope 0.1, as LITEWAY-Light), or "none" (linear)."""
    return {"relu": nn.ReLU(inplace=True), "leaky": nn.LeakyReLU(0.1, inplace=True), "none": nn.Identity()}[kind]


class ConvStem(nn.Module):
    """Stem 1: an ordinary (k x 1) conv from the raw signal to `c_out` maps.

    With one input map, a depthwise-separable conv would learn a single filter and output scaled copies
    of it, so this one block is a full conv.
    """

    def __init__(self, c_out: int, k: int = 5, stride: int = 2, residual: bool = True, act: str = "relu"):
        super().__init__()
        self.conv = nn.Conv2d(1, c_out, (k, 1), (stride, 1), (k // 2, 0), bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = activation(act)
        self.shortcut = Shortcut(1, c_out, stride) if residual else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn(self.conv(x)))
        return y + self.shortcut(x) if self.shortcut is not None else y


class FullMix(nn.Module):
    """Full (k x 1) temporal conv c_in -> c_out -> BN -> ReLU: the full-convolution ablation of a mixing block.

    It mixes maps and time in one kernel, with k c_in c_out weights instead of k c_in + c_in c_out.
    identity=True adds the input back unchanged, as in DWSep.
    """

    def __init__(self, c_in: int, c_out: int, k: int = 5, stride: int = 1, identity: bool = False):
        super().__init__()
        if identity and (stride != 1 or c_in != c_out):
            raise ValueError("an identity shortcut needs stride 1 and equal map counts")
        self.identity = identity
        self.conv = nn.Conv2d(c_in, c_out, (k, 1), (stride, 1), (k // 2, 0), bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn(self.conv(x)))
        return y + x if self.identity else y


class DWSep(nn.Module):
    """Depthwise (k x 1) temporal conv per map -> 1x1 map mixing -> BN -> ReLU.

    dilation > 1 spaces the temporal taps (unstrided blocks only): same weights and MACs, a longer receptive field.

    identity=True adds the input back unchanged (only when stride is 1 and the map count stays the same), so
    the block extends what earlier layers computed instead of replacing it. It adds no parameters.

    relu_mid=True moves the ReLU between the depthwise and the 1x1 conv (depthwise -> BN -> ReLU -> 1x1 -> BN),
    MobileNetV2's linear bottleneck: the block's output is signed instead of rectified. The extra BN folds into the
    depthwise conv for deployment, so weights and MACs stay the same.
    """

    def __init__(self, c_in: int, c_out: int, k: int = 5, stride: int = 1, residual: bool = False,
                 identity: bool = False, dilation: int = 1, relu_mid: bool = False, act: str = "relu"):
        super().__init__()
        if identity and (stride != 1 or c_in != c_out or residual):
            raise ValueError("an identity shortcut needs stride 1, equal map counts and no projected shortcut")
        if dilation > 1 and stride != 1:
            raise ValueError("dilation is only used in unstrided blocks")
        self.identity = identity
        self.dw = nn.Conv2d(c_in, c_in, (k, 1), (stride, 1), (dilation * (k // 2), 0), dilation=(dilation, 1),
                            groups=c_in, bias=False)
        self.dw_bn = nn.BatchNorm2d(c_in) if relu_mid else None
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = activation(act)
        self.shortcut = Shortcut(c_in, c_out, stride) if residual else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dw_bn is not None:  # linear bottleneck: the nonlinearity sits between the two convs
            y = self.bn(self.pw(self.act(self.dw_bn(self.dw(x)))))
        else:
            y = self.act(self.bn(self.pw(self.dw(x))))
        if self.identity:
            return y + x
        return y + self.shortcut(x) if self.shortcut is not None else y


class DWOnly(nn.Module):
    """Depthwise (k x 1) temporal conv per map -> BN -> ReLU, plus the input (identity shortcut). No map mixing.

    The cheap block LITEWAY-Light stacks at T/4: k weights per map, k MACs per map, time step, and sensor.
    """

    def __init__(self, c: int, k: int = 5):
        super().__init__()
        self.dw = nn.Conv2d(c, c, (k, 1), 1, (k // 2, 0), groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.bn(self.dw(x)))


class SensorDropout(nn.Module):
    """During training, zero whole sensors across all maps and time steps: (B, c, T', D) -> same shape."""

    def __init__(self, p: float):
        super().__init__()
        self.drop = nn.Dropout2d(p)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.drop(h.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)


class SensorFusion(nn.Module):
    """Fuse sensors at every time step: (B, c, T', D) -> (B, c*r, T', 1).

    Each map gets its own r combinations of the D sensors (c*r*D weights), a factorized form of
    CNN-HAR's full fusion layer. No ReLU follows, so signed combinations reach the max pooling.

    map_mixing=True then gives each virtual sensor slot its own c -> c matrix (c*c*r more weights), so the
    max can detect different maps' patterns occurring at the same moment.
    """

    def __init__(self, c: int, n_sensors: int, r: int, map_mixing: bool = False):
        super().__init__()
        self.c, self.r = c, r
        self.conv = nn.Conv2d(c, c * r, (1, n_sensors), groups=c, bias=False)
        if map_mixing:
            self.mix = nn.Conv2d(c * r, c * r, 1, groups=r, bias=False)
        self.map_mixing = map_mixing
        self.bn = nn.BatchNorm2d(c * r)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Fusion without its final BatchNorm, for callers that normalize separately."""
        y = self.conv(h)                                                  # (B, c*r, T', 1), ordered by map
        if self.map_mixing:
            B, _, T, _ = y.shape
            by_slot = y.squeeze(-1).view(B, self.c, self.r, T).permute(0, 2, 1, 3).flatten(1, 2)
            y = self.mix(by_slot.unsqueeze(-1))                           # one matrix per slot
        return y

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.bn(self.project(h))


class SeparableFusion(nn.Module):
    """Fuse sensors, then maps, at every time step: (B, c, T', D) -> (B, c*r, T', 1).

    One D -> r matrix is shared by all maps, so a virtual sensor means the same thing for every map, and
    `sensors.weight` shows which sensors form it. One c -> c matrix then mixes maps on each virtual sensor, so
    the following max can detect patterns that occur at the same moment. Costs r*D + c*c weights.
    """

    def __init__(self, c: int, n_sensors: int, r: int):
        super().__init__()
        self.sensors = nn.Conv2d(n_sensors, r, 1, bias=False)
        self.maps = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c * r)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Fusion without its final BatchNorm, for callers that normalize separately."""
        virtual = self.sensors(h.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)   # (B, c, T', r)
        return self.maps(virtual).permute(0, 1, 3, 2).flatten(1, 2).unsqueeze(-1)  # (B, c*r, T', 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.bn(self.project(h))


class AttentionPool(nn.Module):
    """Attention over time: (B, c, T', 1) -> (B, c, 1). One weighting is shared by all maps, as in LITEWAY."""

    def __init__(self, c: int):
        super().__init__()
        self.score = nn.Conv2d(c, 1, 1, bias=False)  # a bias would cancel in the softmax

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return (h * torch.softmax(self.score(h), dim=2)).sum(dim=2)
