"""Building blocks of NanoHAR.

Tensor layout everywhere: (batch, maps, time, sensors). Every kernel is (k x 1), i.e. it
slides along time only, and the same weights are applied to every sensor channel.
Convolutions followed by BatchNorm carry no bias (BN absorbs it when folded for deployment).
Only ReLU, sigmoid and tanh are used: all have int8 kernels in TFLite Micro / CMSIS-NN.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Shortcut(nn.Sequential):
    """Residual path that matches the main path's (stride, maps).

    antialias=False: strided 1x1 conv (takes every `stride`-th sample, as in LITEWAY).
    antialias=True:  average over `stride` samples first, then 1x1 conv, so content above
                     the new Nyquist frequency does not alias into the residual.
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1, antialias: bool = False):
        layers: list[nn.Module] = []
        if antialias and stride > 1:
            layers.append(nn.AvgPool2d((stride, 1), (stride, 1), ceil_mode=True))
            layers.append(nn.Conv2d(c_in, c_out, 1, bias=False))
        else:
            layers.append(nn.Conv2d(c_in, c_out, 1, (stride, 1), bias=False))
        layers.append(nn.BatchNorm2d(c_out))
        super().__init__(*layers)


class ConvStem(nn.Module):
    """Stem 1: an ordinary (k x 1) conv from the single raw signal to `c_out` maps.

    With one input map, a depthwise-separable conv collapses to one filter whose output is
    copied with different gains (a rank-1 filter bank). An ordinary conv learns `c_out`
    independent filters for ~2x the (still tiny) cost.
    """

    def __init__(self, c_out: int, k: int = 5, stride: int = 2, antialias: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(1, c_out, (k, 1), (stride, 1), (k // 2, 0), bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = Shortcut(1, c_out, stride, antialias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x))) + self.shortcut(x)


class DWSep(nn.Module):
    """Depthwise (k x 1) temporal conv per map -> 1x1 map mixing -> BN -> ReLU.

    dw_act=True inserts BN + ReLU between depthwise and pointwise (MobileNet v1 style).
    residual=True adds a Shortcut (used only in the early, high-resolution blocks).
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k: int = 5,
        stride: int = 1,
        residual: bool = False,
        antialias: bool = False,
        dw_act: bool = False,
    ):
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, (k, 1), (stride, 1), (k // 2, 0), groups=c_in, bias=False)
        self.dw_post = (
            nn.Sequential(nn.BatchNorm2d(c_in), nn.ReLU(inplace=True)) if dw_act else nn.Identity()
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = Shortcut(c_in, c_out, stride, antialias) if residual else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn(self.pw(self.dw_post(self.dw(x)))))
        return y + self.shortcut(x) if self.shortcut is not None else y


class TiedHighway(nn.Module):
    """Gated temporal block (after LITEWAY's SCTM), applied per sensor.

    One projection z yields both the candidate tanh(z) and the gate sigmoid(z):
        out = sigmoid(z) * tanh(z) + (1 - sigmoid(z)) * x
    The carry path is the identity, so the block keeps its input where the gate is closed.
    """

    def __init__(self, c: int, k: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(c, c, (k, 1), 1, (k // 2, 0), groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pw(self.bn(self.dw(x)))
        g = torch.sigmoid(z)
        return g * torch.tanh(z) + (1.0 - g) * x


class SensorPool(nn.Module):
    """Summarise each sensor over time: attention pooling + max pooling, concatenated.

    (B, c, T', D) -> (B, 2c, D). The softmax runs over time separately for every sensor.
    """

    def __init__(self, c: int):
        super().__init__()
        self.score = nn.Conv2d(c, 1, 1, bias=False)  # a bias would cancel in the softmax

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(h), dim=2)
        return torch.cat([(h * w).sum(dim=2), h.amax(dim=2)], dim=1)
