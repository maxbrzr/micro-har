"""NanoHAR: a sensor-based HAR model with CNN-HAR's layout at a fraction of its cost.

Pipeline (shapes for one window of T time steps and D sensor channels):

    input            (B, 1, T, D)
    1 stem 1         (B, c1, T/2, D)   ordinary k5 conv, stride 2, residual
    2 stem 2         (B, c2, T/4, D)   depthwise-separable, stride 2, residual
    3 mixing blocks  (B, c2, T', D)    depthwise-separable with map mixing; T' = T / 2^n_strides
    4 sensor fusion  (B, c2*r, T', 1)  r learned combinations of the sensors per map, every time step
    5 global max     (B, c2*r)         over time
    6 classifier     (B, n_classes)

Blocks 1-3 share weights across sensors, so their cost in parameters does not depend on D. By default the
model adapts to its input: n_strides follows T and r follows D and the width (see NanoHARConfig.resolve).
`separable_fusion=True` replaces block 4 with a sensor matrix shared by all maps, then a map-mixing matrix.
`map_mixing=True` keeps block 4's per-map sensor weights and adds map mixing within each virtual sensor.
Dropout (0.3 by default) is applied to the encoder's output on its way into block 4.
`mean_pool=True` adds the mean over time to block 5, and `sensor_dropout` removes whole sensors during training.
`multi_scale=True` (with n_mix >= 2) fuses and pools the views before and after the extra blocks, side by side.
`attention_pool=True` replaces block 5 with attention over time, for the ablation.
`view_pool` pools the multi_scale views by max ("max"), max and mean ("mixed": short max, long mean), mean, or
max and attention ("attention": short max, long view weighted by a learned softmax over time, as in LITEWAY).
`dropout_site="pooled"` moves dropout from the fusion input to the classifier input.
`fusion_scale` multiplies the automatic number of fused features (r follows).
`dilate=True` gives the extra mixing blocks dilations 2, 4, ..., so n_strides=2 keeps a long receptive field.
`fine_blocks=n` adds n blocks at T/4 after stem 2 (before the third stride), depthwise-only or, with
`fine_mix=True`, full mixing blocks; both with an identity shortcut.
`full_mix=True` makes the strided and extra mixing blocks full (k x 1) convs instead of depthwise-separable.
`short_after=n` takes the short view after n of the extra mixing blocks instead of right after the strided ones.
`early_short=True` takes the short view after stem 2, at T/4, so the classifier sees one view at the finer resolution.
`head_hidden=n` gives the classifier a hidden layer of n units with ReLU (cross-channel interactions after pooling),
`head_residual=True` keeps the linear classifier and adds that layer as a branch starting at zero.
`input_proj=m` mixes the D input channels linearly into m before stem 1 (only when D > m), so the encoder's filters
see combinations of sensors, as in LITEWAY-Light's input projection, and blocks 1-4 run on m channels instead of D.
"""
from __future__ import annotations

from dataclasses import asdict, replace

import torch
import torch.nn as nn

from .config import NanoHARConfig
from .layers import AttentionPool, ConvStem, DWOnly, DWSep, FullMix, SensorDropout, SensorFusion, SeparableFusion


class NanoHAR(nn.Module):
    """NanoHAR classifier. Input (B, T, D) or (B, 1, T, D); output logits (B, n_classes)."""

    def __init__(self, n_channels: int, n_classes: int, n_timesteps: int, config: NanoHARConfig | None = None,
                 **overrides):
        super().__init__()
        cfg = replace(config or NanoHARConfig(), **overrides)
        n_encoded = cfg.encoded_channels(n_channels)
        cfg = cfg.resolve(n_timesteps, n_encoded)
        if cfg.virtual_sensors > n_encoded:
            raise ValueError(f"virtual_sensors={cfg.virtual_sensors} exceeds the {n_encoded} encoded channels")
        self.config = cfg
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_encoded = n_encoded
        self.input_proj = nn.Linear(n_channels, n_encoded, bias=False) if n_encoded < n_channels else nn.Identity()
        c1, c2, k = cfg.stem_width, cfg.width, cfg.kernel

        fine = [DWSep(c2, c2, k=k, stride=1, identity=True, relu_mid=cfg.relu_mid) if cfg.fine_mix else DWOnly(c2, k=k)
                for _ in range(cfg.fine_blocks)]
        if cfg.full_mix:  # ablation: full (k x 1) convs instead of depthwise-separable mixing blocks
            strided = [FullMix(c2, c2, k=k, stride=2) for _ in range(cfg.n_strides - 2)]
            extra = [FullMix(c2, c2, k=k, identity=cfg.mix_residual) for _ in range(cfg.n_mix - 1)]
        else:
            strided = [DWSep(c2, c2, k=k, stride=2, relu_mid=cfg.relu_mid) for _ in range(cfg.n_strides - 2)]
            extra = [DWSep(c2, c2, k=k, stride=1, identity=cfg.mix_residual,
                           dilation=2 ** (i + 1) if cfg.dilate else 1, relu_mid=cfg.relu_mid)
                     for i in range(cfg.n_mix - 1)]
        self.encoder = nn.Sequential(
            ConvStem(c1, k=k, stride=2, residual=cfg.stem_shortcut(1),
                     act="none" if cfg.stem1_linear else cfg.stem_act),
            DWSep(c1, c2, k=k, stride=2, residual=cfg.stem_shortcut(2), relu_mid=cfg.relu_mid, act=cfg.stem_act),
            *fine,
            *strided,
            *extra,
        )
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.pooled_dropout = cfg.dropout_site == "pooled"
        self.sensor_dropout = SensorDropout(cfg.sensor_dropout) if cfg.sensor_dropout > 0 else nn.Identity()
        if cfg.separable_fusion:
            self.fusion = SeparableFusion(c2, n_encoded, cfg.virtual_sensors)
        else:
            self.fusion = SensorFusion(c2, n_encoded, cfg.virtual_sensors, cfg.map_mixing)
        if cfg.attention_pool:
            self.attention = AttentionPool(c2 * cfg.virtual_sensors)
        # Encoder blocks before the short view: all strided ones, or only the two stems with early_short.
        self.n_short = 2 if cfg.early_short else 2 + len(fine) + len(strided) + cfg.short_after
        if cfg.multi_scale:
            # Fusion weights are shared by both views, but each view needs its own BatchNorm statistics:
            # the views differ in scale, and one shared running average would fit neither at test time.
            self.long_bn = nn.BatchNorm2d(c2 * cfg.virtual_sensors)
            if cfg.view_pool == "attention":
                self.long_attention = AttentionPool(c2 * cfg.virtual_sensors)
        n_pooled = c2 * cfg.virtual_sensors * (2 if cfg.mean_pool or cfg.multi_scale else 1)
        if cfg.head_hidden and cfg.head_residual:
            self.classifier = ResidualHead(n_pooled, cfg.head_hidden, n_classes)
        elif cfg.head_hidden:
            self.classifier = nn.Sequential(nn.Linear(n_pooled, cfg.head_hidden), nn.ReLU(inplace=True),
                                            nn.Linear(cfg.head_hidden, n_classes))
        else:
            self.classifier = nn.Linear(n_pooled, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Embedding before the classifier, shape (B, c2 * virtual_sensors)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[-1] != self.n_channels:
            raise ValueError(f"expected {self.n_channels} sensor channels, got {x.shape[-1]}")
        x = self.input_proj(x)  # (B, 1, T, D) -> (B, 1, T, m): mixes the sensor axis only
        if self.config.multi_scale:
            # Same fusion weights for both views; the classifier sees the peaks of each side by side.
            h = x
            for i, block in enumerate(self.encoder):
                h = block(h)
                if i == self.n_short - 1:
                    short = h
            prepare = lambda v: self.sensor_dropout(v if self.pooled_dropout else self.dropout(v))  # noqa: E731
            short_fused = self.fusion(prepare(short))
            long_fused = self.long_bn(self.fusion.project(prepare(h)))
            pool = self.config.view_pool
            short_view = short_fused.mean(dim=2) if pool == "mean" else short_fused.amax(dim=2)
            if pool == "attention":
                long_view = self.long_attention(long_fused)
            else:
                long_view = long_fused.amax(dim=2) if pool == "max" else long_fused.mean(dim=2)
            pooled = torch.cat([short_view, long_view], dim=1).flatten(1)
            return self.dropout(pooled) if self.pooled_dropout else pooled
        h = self.encoder(x)
        fused = self.fusion(self.sensor_dropout(h if self.pooled_dropout else self.dropout(h)))
        pooled = self.attention(fused) if self.config.attention_pool else fused.amax(dim=2)
        if self.config.mean_pool:
            pooled = torch.cat([pooled, fused.mean(dim=2)], dim=1)
        pooled = pooled.flatten(1)
        return self.dropout(pooled) if self.pooled_dropout else pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def extra_repr(self) -> str:
        return f"n_channels={self.n_channels}, n_classes={self.n_classes}, config={asdict(self.config)}"


class ResidualHead(nn.Module):
    """Linear classifier plus a hidden ReLU branch: logits = W x + V relu(U x). The branch starts at zero, so training
    starts from the plain linear classifier and the branch only adds interactions between the pooled features."""

    def __init__(self, n_in: int, hidden: int, n_out: int):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.hidden = nn.Linear(n_in, hidden)
        self.out = nn.Linear(hidden, n_out, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.out(torch.relu(self.hidden(x)))


def count_parameters(model: nn.Module, include_bn: bool = False) -> int:
    """Trainable parameters; BatchNorm excluded by default since it folds away at deployment."""
    bn = (nn.BatchNorm1d, nn.BatchNorm2d)
    return sum(
        p.numel()
        for m in model.modules()
        if include_bn or not isinstance(m, bn)
        for p in m.parameters(recurse=False)
        if p.requires_grad
    )
