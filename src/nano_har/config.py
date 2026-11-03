"""NanoHAR hyperparameters (no PyTorch dependency, shared by the model and the cost model)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NanoHARConfig:
    stem_width: int = 4        # c1: maps after stem 1
    width: int = 8             # c2: maps from stem 2 on
    kernel: int = 5            # temporal kernel of the strided blocks
    gate_kernel: int = 3       # temporal kernel of the tied-gate block
    n_mix: int = 1             # mixing blocks; the first is strided, extra ones are not
    rank: int = 4              # per-sensor features kept before unification
    unify: int = 16            # hidden units of the unification layer
    dropout: float = 0.2
    full_stem: bool = True     # stem 1 as ordinary conv (False: depthwise-separable, as LITEWAY)
    antialias: bool = False    # average before striding in the residual shortcuts
    dw_act: bool = False       # BN + ReLU between depthwise and pointwise convs
    gate: bool = True          # include the tied-gate temporal block

    def __post_init__(self) -> None:
        if self.kernel % 2 == 0 or self.gate_kernel % 2 == 0:
            raise ValueError("kernels must be odd so strided convs and shortcuts stay aligned")
        if self.n_mix < 1:
            raise ValueError("n_mix must be >= 1 (the first mixing block does the third stride)")
        for name in ("stem_width", "width", "rank", "unify"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
