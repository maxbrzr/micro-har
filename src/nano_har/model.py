"""NanoHAR: a sensor-based HAR model smaller than LITEWAY-Light that borrows CNN-HAR's structure.

Pipeline (shapes for one window of T time steps and D sensor channels):

    input            (B, 1, T, D)
    1 stem 1         (B, c1, T/2, D)   ordinary k5 conv, stride 2, residual
    2 stem 2         (B, c2, T/4, D)   depthwise-separable, stride 2, residual
    3 mixing block   (B, c2, T/8, D)   depthwise-separable WITH map mixing, stride 2
      (+ n_mix-1 unstrided mixing blocks)
    4 tied-gate      (B, c2, T/8, D)   sigmoid(z)*tanh(z) + (1-sigmoid(z))*x
    5 sensor pool    (B, 2*c2, D)      attention + max over time, per sensor
    6 squeeze        (B, rank*D)       1x1, shared across sensors, then flatten
    7 unification    (B, unify)        dropout -> linear -> ReLU (sensor-specific weights)
    8 classifier     (B, n_classes)

Blocks 1-6 share weights across sensors, so their cost in parameters does not depend on D;
only blocks 7-8 do.
"""
from __future__ import annotations

from dataclasses import asdict, replace

import torch
import torch.nn as nn

from .config import NanoHARConfig
from .layers import ConvStem, DWSep, SensorPool, TiedHighway


class NanoHAR(nn.Module):
    """NanoHAR classifier. Input (B, T, D) or (B, 1, T, D); output logits (B, n_classes)."""

    def __init__(self, n_channels: int, n_classes: int, config: NanoHARConfig | None = None, **overrides):
        super().__init__()
        cfg = replace(config or NanoHARConfig(), **overrides)
        self.config = cfg
        self.n_channels = n_channels
        self.n_classes = n_classes
        c1, c2, k = cfg.stem_width, cfg.width, cfg.kernel

        stem1: nn.Module = (
            ConvStem(c1, k=k, stride=2, antialias=cfg.antialias)
            if cfg.full_stem
            else DWSep(1, c1, k=k, stride=2, residual=True, antialias=cfg.antialias)
        )
        blocks: list[nn.Module] = [
            stem1,
            DWSep(c1, c2, k=k, stride=2, residual=True, antialias=cfg.antialias, dw_act=cfg.dw_act),
            DWSep(c2, c2, k=k, stride=2, dw_act=cfg.dw_act),
        ]
        blocks += [DWSep(c2, c2, k=k, stride=1, dw_act=cfg.dw_act) for _ in range(cfg.n_mix - 1)]
        if cfg.gate:
            blocks.append(TiedHighway(c2, k=cfg.gate_kernel))
        self.encoder = nn.Sequential(*blocks)

        self.pool = SensorPool(c2)
        self.squeeze = nn.Conv1d(2 * c2, cfg.rank, 1, bias=False)
        self.unify = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.rank * n_channels, cfg.unify),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(cfg.unify, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Embedding before the classifier, shape (B, unify)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[-1] != self.n_channels:
            raise ValueError(f"expected {self.n_channels} sensor channels, got {x.shape[-1]}")
        h = self.encoder(x)                    # (B, c2, T/8, D)
        s = self.pool(h)                       # (B, 2*c2, D)
        s = self.squeeze(s).flatten(1)         # (B, rank*D)
        return self.unify(s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def extra_repr(self) -> str:
        return f"n_channels={self.n_channels}, n_classes={self.n_classes}, config={asdict(self.config)}"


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
