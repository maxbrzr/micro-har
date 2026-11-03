"""Models selectable from the training CLI."""
from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn

from .baselines import CNNHAR, LITEWAYLightClassifier
from .model import NanoHAR

# Each builder takes (n_timesteps, n_channels, n_classes).
MODELS: dict[str, Callable[[int, int, int], nn.Module]] = {
    "cnn-har": lambda T, D, C: CNNHAR(D, C),
    "liteway-light": lambda T, D, C: LITEWAYLightClassifier(D, C, T),
    "nano-har": lambda T, D, C: NanoHAR(D, C),
}


def build_model(name: str, n_timesteps: int, n_channels: int, n_classes: int) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](n_timesteps, n_channels, n_classes)
