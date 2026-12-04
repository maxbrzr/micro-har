"""V16 HAR (an earlier architecture-search candidate, not a released model)

Kept only because its measured operators (mcu/results/nrf5340_cmsisnn_ops.csv) are part of the latency-model fit;
mcu/gen_ops.py rebuilds their operator lists from this module. It is not registered as a trainable model.

v16 picks one of two per-axis trunks from the number of sensor axes D, then runs the same tail:

  Few axes (D < 9: WISDM, UniMiB-SHAR, HAPT, USC-HAD) - conv stem
    input         (B, 1, T, D)       the window as a one-channel image
    axis stem     (B, 12, T/8, D)    three k7 x 1 convs, stride 2, shared by all axes: 1 -> 4 -> 8 -> 12 maps
    fusion        (B, c, T', 1)      ordinary 1 x D conv over all axes (stride 2 if a fourth halving is left)

  Many axes (D >= 9) - FULLY_CONNECTED patch stem
    input         (B, 1, T, D)
    patch layer   (B, D, T/4, 8)     each axis's patches of 4 steps through one shared FULLY_CONNECTED
    pair layer    (B, 12, T/8, D)    pairs of steps x 8 maps through one shared FULLY_CONNECTED (+ BatchNorm
                                     when D < 40)
    fusion        (B, c, T', 1)      D < 40: FULLY_CONNECTED over axes x maps of a time step, with BatchNorm
                                     D >= 40: ordinary 1 x D conv (the FC fusion lost F1 on DSADS and PAMAP2)

  Tail (both trunks)
    short view    max pool over time
    extra         one depthwise-separable k x 1 conv (k7 few-axis, k5 many-axis) with an identity shortcut
    long views    max pool, and attention pool (softmax weights over time from a 1 x 1 conv)
    classifier    on the three views side by side, after dropout 0.45

The trunk width c is 8 * sqrt(D) rounded to a multiple of 8 within [16, 48], raised to at least 24 maps
(few-axis) or 32 maps (many-axis). The time axis is halved 3 times, or 4 times for windows of about 300 steps.
Every conv is followed by BatchNorm (folded at export) and ReLU (fused).

The parameter names and the computation match the v15 chain in model_v4.py (NanoHARv4 + NanoHARv15Config) with
dropout 0.45, so runs trained as nano-har-v15+dropout=0.45 load into this class unchanged.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_STEPS = 19      # time steps left after downsampling (3 halvings of a 150-step window)
MIN_STRIDES = 3
MAX_STRIDES = 4
WIDTH_PER_ROOT_AXIS = 8.0
MIN_AUTO_WIDTH, MAX_AUTO_WIDTH = 16, 48


@dataclass(frozen=True)
class NanoHARv16Config:
    """NanoHAR-v16 hyperparameters. 0 means automatic for width and n_strides."""
    # choice of trunk
    fc_stem_min_axes: int = 9    # D >= this: FULLY_CONNECTED patch stem; below: conv stem
    fusion_fc_max_axes: int = 40  # patch-stem windows with D < this fuse with a normalized FULLY_CONNECTED
    # few-axis conv stem
    few_axis_maps: int = 4       # maps of the first k x 1 conv
    few_axis_layers: int = 3     # strided k x 1 convs before fusion
    few_axis_kernel: int = 7     # temporal kernel of the stem and the extra conv on few-axis windows
    few_axis_min_width: int = 24
    # many-axis patch stem
    stem_patch: int = 4          # steps per patch of the first FULLY_CONNECTED (a power of two >= 2)
    axis_maps: int = 8           # features per patch
    axis_layers: int = 2         # the patch layer plus FULLY_CONNECTED pair layers
    kernel: int = 5              # temporal kernel of the extra conv on many-axis windows
    min_width: int = 32
    # shared
    axis_width: int = 12         # maps after the last axis layer (they widen linearly to it)
    width: int = 0               # trunk maps after fusion (0: from the axis count, see the module docstring)
    fusion_kernel: int = 1       # temporal kernel of the fusing conv (the FULLY_CONNECTED fusion needs 1)
    n_strides: int = 0           # halvings of the time axis (0: 3, or 4 for long windows)
    n_extra: int = 1             # unstrided residual convs after fusion
    dropout: float = 0.45

    def __post_init__(self) -> None:
        if self.stem_patch < 2 or self.stem_patch & (self.stem_patch - 1):
            raise ValueError("stem_patch must be a power of two >= 2")
        if (self.few_axis_kernel % 2 == 0 or self.kernel % 2 == 0 or self.fusion_kernel % 2 == 0):
            raise ValueError("kernels must be odd so strided convs stay aligned")
        if self.few_axis_layers < 1 or self.axis_layers < 1 or self.n_extra < 0:
            raise ValueError("few_axis_layers and axis_layers must be >= 1, n_extra >= 0")
        if self.width < 0 or (self.n_strides and self.n_strides < MIN_STRIDES):
            raise ValueError(f"width must be >= 0 and n_strides 0 or >= {MIN_STRIDES}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def resolve(self, n_timesteps: int, n_channels: int) -> NanoHARv16Config:
        """Fill in the automatic width and stride count for a window of n_timesteps x n_channels."""
        few = n_channels < self.fc_stem_min_axes
        width = self.width
        if not width:
            raw = WIDTH_PER_ROOT_AXIS * math.sqrt(n_channels)
            width = int(min(MAX_AUTO_WIDTH, max(MIN_AUTO_WIDTH, 8 * int(raw / 8 + 0.5))))
            width = max(width, self.few_axis_min_width if few else self.min_width)
        strides = self.n_strides or min(MAX_STRIDES, max(MIN_STRIDES,
                                                         round(math.log2(n_timesteps / TARGET_STEPS))))
        return replace(self, width=width, n_strides=strides)


def conv_bn_relu(c_in: int, c_out: int, kernel: tuple[int, int], stride: int = 1,
                 separable: bool = False) -> nn.Sequential:
    """k x w conv (stride along time) + BatchNorm + ReLU; `separable` splits a k x 1 conv into depthwise + 1 x 1."""
    pad = (kernel[0] // 2, 0)
    if separable:
        convs = [nn.Conv2d(c_in, c_in, kernel, (stride, 1), pad, groups=c_in, bias=False),
                 nn.Conv2d(c_in, c_out, 1, bias=False)]
    else:
        convs = [nn.Conv2d(c_in, c_out, kernel, (stride, 1), pad, bias=False)]
    return nn.Sequential(*convs, nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Residual(nn.Module):
    def __init__(self, body: nn.Module):
        super().__init__()
        self.body = body

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class PatchAxis(nn.Module):
    """(B, 1, T, D) -> (B, D, T/p, m): each axis's non-overlapping patches of p steps through one FULLY_CONNECTED
    layer shared by all axes. The output stays axis-major so the pair layers are plain reshapes."""

    def __init__(self, p: int, m: int):
        super().__init__()
        self.p = p
        self.fc = nn.Linear(p, m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t, d = x.shape
        n = t // self.p
        h = x[:, 0].transpose(1, 2)[:, :, :n * self.p]                       # (B, D, T')
        return torch.relu(self.fc(h.reshape(b, d, n, self.p)))               # (B, D, T/p, m)


class PairAxis(nn.Module):
    """(B, D, t, m) -> (B, D, t/2, n), or (B, n, t/2, D) for the last axis layer: pairs of steps of each axis's
    m maps through one FULLY_CONNECTED layer shared by all axes (a 2 x 1 conv with stride 2, as a matmul)."""

    def __init__(self, m: int, n: int, norm: bool, nchw_out: bool):
        super().__init__()
        self.fc = nn.Linear(2 * m, n)
        self.norm = nn.BatchNorm1d(n) if norm else None
        self.nchw_out = nchw_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, d, t, m = x.shape
        y = self.fc(x[:, :, :t // 2 * 2].reshape(b, d, t // 2, 2 * m))       # (B, D, t/2, n)
        if self.norm is not None:
            y = self.norm(y.reshape(-1, y.shape[-1])).reshape(y.shape)
        y = torch.relu(y)
        return y.permute(0, 3, 2, 1) if self.nchw_out else y


class FusionFC(nn.Module):
    """(B, m, t, D) -> (B, c, t/s, 1): all axes x maps of a time step through one normalized FULLY_CONNECTED."""

    def __init__(self, m: int, d: int, c: int, stride: int):
        super().__init__()
        self.stride = stride
        self.fc = nn.Linear(m * d, c)
        self.norm = nn.BatchNorm1d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, m, _, d = x.shape
        h = x.permute(0, 2, 3, 1)[:, ::self.stride]                         # (B, t/s, D, m)
        h = self.fc(h.reshape(b, h.shape[1], d * m))                        # (B, t/s, c)
        h = torch.relu(self.norm(h.reshape(-1, h.shape[-1])).reshape(h.shape))
        return h.transpose(1, 2).unsqueeze(-1)


def time_pool(x: torch.Tensor, kind: str) -> torch.Tensor:
    """Pool (B, c, t, 1) over time with a pooling op (MAX_POOL_2D / AVERAGE_POOL_2D), not a reduction."""
    kernel = (x.shape[2], 1)
    return (F.max_pool2d(x, kernel) if kind == "max" else F.avg_pool2d(x, kernel)).flatten(1)


def widen(start: int, end: int, layers: int) -> list[int]:
    """Map counts of `layers` axis layers growing linearly from start to end, in multiples of 4."""
    return [start] + [4 * round((start + (end - start) * (i + 1) / (layers - 1)) / 4) for i in range(layers - 1)]


class NanoHARv16(nn.Module):
    """NanoHAR-v16 classifier. Input (B, T, D) or (B, 1, T, D); output logits (B, n_classes)."""

    config_class = NanoHARv16Config

    def __init__(self, n_channels: int, n_classes: int, n_timesteps: int, config: NanoHARv16Config | None = None,
                 **overrides):
        super().__init__()
        cfg = replace(config or NanoHARv16Config(), **overrides).resolve(n_timesteps, n_channels)
        self.config = cfg
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.few_axis = few = n_channels < cfg.fc_stem_min_axes
        c, D = cfg.width, n_channels

        if few:
            k = cfg.few_axis_kernel
            maps = widen(cfg.few_axis_maps, cfg.axis_width, cfg.few_axis_layers)
            halvings = cfg.few_axis_layers
            self.axis_stem = nn.Sequential(*[conv_bn_relu(a, b, (k, 1), 2) for a, b in zip([1] + maps, maps)])
        else:
            k = cfg.kernel
            maps = widen(cfg.axis_maps, cfg.axis_width, cfg.axis_layers)
            halvings = int(math.log2(cfg.stem_patch)) + cfg.axis_layers - 1
            last = len(maps) - 2
            self.axis_stem = nn.Sequential(PatchAxis(cfg.stem_patch, maps[0]),
                                           *[PairAxis(a, b, D < cfg.fusion_fc_max_axes, i == last)
                                             for i, (a, b) in enumerate(zip(maps, maps[1:]))])
        if cfg.n_strides > halvings + 1:
            raise ValueError(f"n_strides {cfg.n_strides} needs more halvings than the trunk ({halvings}) and "
                             "fusion (1) provide")
        stride = 2 if cfg.n_strides > halvings else 1
        if not few and D < cfg.fusion_fc_max_axes and cfg.fusion_kernel == 1:
            self.fusion = FusionFC(maps[-1], D, c, stride)
        else:
            self.fusion = conv_bn_relu(maps[-1], c, (cfg.fusion_kernel, D), stride)

        self.extra = nn.Sequential(*[Residual(conv_bn_relu(c, c, (k, 1), 1, separable=True))
                                     for _ in range(cfg.n_extra)])
        self.attention = nn.Conv2d(c, 1, 1) if cfg.n_extra else None
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(c * (3 if cfg.n_extra else 1), n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)                                              # (B, 1, T, D)
        if x.shape[-1] != self.n_channels:
            raise ValueError(f"expected {self.n_channels} sensor channels, got {x.shape[-1]}")
        h = self.fusion(self.axis_stem(x))                                  # (B, c, T', 1)
        views = [time_pool(h, "max")]
        if self.attention is not None:
            h = self.extra(h)
            # softmax over time, then a weighted average: AVERAGE_POOL_2D of h * w, times the length
            w = torch.softmax(self.attention(h), dim=2)
            views += [time_pool(h, "max"), time_pool(h * w, "mean") * h.shape[2]]
        return torch.cat(views, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.features(x)))

    def extra_repr(self) -> str:
        return f"n_channels={self.n_channels}, n_classes={self.n_classes}, config={asdict(self.config)}"
