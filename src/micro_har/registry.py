"""Models selectable from the training CLI."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch.nn as nn

from .config import NanoHARConfig, micro_har_config
from .baselines import (CNNHAR, LITEWAYClassifier, LITEWAYLightClassifier, MLPHARClassifier, RandomForestHAR,
                        TinierHARClassifier, TinyHARClassifier)
from .micro_har import MicroHAR
from .model import NanoHAR
from .model_king import NanoHARv16

# Each builder takes (n_timesteps, n_channels, n_classes).
MODELS: dict[str, Callable[[int, int, int], nn.Module]] = {
    "cnn-har": lambda T, D, C: CNNHAR(D, C),
    "liteway-light": lambda T, D, C: LITEWAYLightClassifier(D, C, T),
    "liteway": lambda T, D, C: LITEWAYClassifier(D, C, T),
    "tinierhar": lambda T, D, C: TinierHARClassifier(D, C, T),
    "tinyhar": lambda T, D, C: TinyHARClassifier(D, C, T),
    "mlp-har": lambda T, D, C: MLPHARClassifier(D, C, T),
    "random-forest": lambda T, D, C: RandomForestHAR(D, C, T),  # fitted, not trained (train.py)
    "nano-har": lambda T, D, C: NanoHAR(D, C, T),
    "micro-har": lambda T, D, C: MicroHAR(D, C, T),
    "king": lambda T, D, C: NanoHARv16(D, C, T),  # v16 from the architecture search (model_king.py)
}
CONFIGURABLE = {"nano-har": NanoHAR, "micro-har": MicroHAR}


def default_config(name: str) -> NanoHARConfig:
    return micro_har_config() if name == "micro-har" else NanoHARConfig()


def parse_model_spec(spec: str) -> tuple[str, dict]:
    """Split "nano-har+width=8,residual=false" into ("nano-har", {"width": 8, "residual": False})."""
    name, _, options = spec.partition("+")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    if options and name not in CONFIGURABLE:
        raise ValueError(f"{name} takes no options; only {' and '.join(CONFIGURABLE)} do")
    defaults = default_config(name)
    overrides: dict = {}
    for option in filter(None, options.split(",")):
        key, sep, value = option.partition("=")
        if not sep or not hasattr(defaults, key):
            raise ValueError(f"bad option {option!r}; expected field=value with a NanoHARConfig field")
        if isinstance(getattr(defaults, key), bool):
            if value not in ("true", "false"):
                raise ValueError(f"{key} must be true or false, got {value!r}")
            overrides[key] = value == "true"
        else:
            overrides[key] = type(getattr(defaults, key))(value)
    replace(defaults, **overrides)  # runs the config's own validation
    return name, overrides


def canonical_model(spec: str) -> str:
    """One spelling per architecture (sorted options, defaults dropped), so runs and folders line up."""
    name, overrides = parse_model_spec(spec)
    defaults = default_config(name)
    kept = {k: v for k, v in sorted(overrides.items()) if v != getattr(defaults, k)}
    options = ",".join(f"{k}={str(v).lower()}" for k, v in kept.items())
    return f"{name}+{options}" if options else name


def build_model(spec: str, n_timesteps: int, n_channels: int, n_classes: int) -> nn.Module:
    name, overrides = parse_model_spec(spec)
    if overrides:
        return CONFIGURABLE[name](n_channels, n_classes, n_timesteps, **overrides)
    return MODELS[name](n_timesteps, n_channels, n_classes)
