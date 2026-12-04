"""MicroHAR: tiny human activity recognition models for microcontrollers."""
from __future__ import annotations

from .config import NanoHARConfig

__all__ = ["MicroHAR", "NanoHAR", "NanoHARConfig", "count_parameters"]
__version__ = "0.1.0"


def __getattr__(name: str):
    # Import the PyTorch model lazily so the config and cost model work without torch.
    if name in ("NanoHAR", "count_parameters"):
        from . import model

        return getattr(model, name)
    if name == "MicroHAR":
        from .micro_har import MicroHAR

        return MicroHAR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
