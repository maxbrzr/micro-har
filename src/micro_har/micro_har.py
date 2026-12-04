"""MicroHAR: NanoHAR made for microcontroller inference with CMSIS-NN (docs/notes/architecture-next.md).

Same layout as NanoHAR, changed where the on-device measurements (docs/notes/findings.md, section 8) showed time going
to operators that do not pay for themselves:

    input            (B, 1, T, D)
    1 stem 1         (B, 4, T/2, D)    ordinary k5 conv, stride 2, BN, linear (no activation, no shortcut)
    2 stem 2         (B, 8, T/4, D)    depthwise-separable, stride 2, ReLU (the first nonlinearity, no shortcut)
    3 mixing blocks  (B, 8, T', D)     depthwise-separable; T' = T / 2^n_strides
    4 sensor fusion  (B, 8*r, T', 1)   r combinations of the sensors per map; r = 2, 4 or 8
    5 global max     (B, 2*8*r)        over time, short and long view side by side
    6 classifier     (B, n_classes)

- No stem shortcuts: their 1x1 projections and adds over the two largest tensors were about 40 % of NanoHAR's
  latency. The linear stem 1 passes signed values to stem 2, which is what the shortcuts provided (findings 4.9).
- r = 2 below 4 channels, 4 below 16, 8 from 16 on (fusion_rule="pow2"). Fusion runs as a depthwise conv with
  channel multiplier r, which CMSIS-NN runs on its fast path only for multiples of 4.
- Deployment: every block maps to one CMSIS-NN operator (conv, depthwise conv, max pool, fully connected) with BN
  folded and ReLU fused; no add and no transpose (layout in docs/notes/architecture-next.md).

Built on NanoHAR's code with a fixed configuration (config.MICRO_HAR_DEFAULTS), so options for ablations still
work as micro-har+relu_mid=true and the cost and latency models apply unchanged.
"""
from __future__ import annotations

from dataclasses import replace

from .config import NanoHARConfig, micro_har_config
from .model import NanoHAR


class MicroHAR(NanoHAR):
    """MicroHAR classifier. Input (B, T, D) or (B, 1, T, D); output logits (B, n_classes)."""

    def __init__(self, n_channels: int, n_classes: int, n_timesteps: int, config: NanoHARConfig | None = None,
                 **overrides):
        super().__init__(n_channels, n_classes, n_timesteps, replace(config or micro_har_config(), **overrides))
