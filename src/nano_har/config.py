"""NanoHAR hyperparameters (no PyTorch dependency, shared by the model and the cost model)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

TARGET_STEPS = 19      # time steps left after downsampling (3 strides of a 150-step window)
MIN_STRIDES = 3        # a third stride halves the cost of everything after it without shrinking the receptive field
MIN_EXPLICIT_STRIDES = 2  # the two stem blocks always stride; set n_strides=2 to keep T/4 on short windows
MAX_STRIDES = 4        # one extra block; a fifth would no longer stay below LITEWAY-Light on few channels
FUSED_FEATURES_PER_ROOT_CHANNEL = 11  # fused features = this * sqrt(channels)
MAX_FUSED_FEATURES = 120  # old cap, binds only at >= 119 channels; see max_fused and docs/scaling-rule.md


@dataclass(frozen=True)
class NanoHARConfig:
    stem_width: int = 4        # maps after stem 1
    width: int = 8             # maps from stem 2 on
    kernel: int = 5            # temporal kernel of every conv
    n_mix: int = 3             # mixing blocks after the strided ones: extra unstrided blocks lengthen the view
    mix_residual: bool = False  # ablation: identity shortcut around each extra (unstrided) mixing block
    multi_scale: bool = True   # pool the views before and after the extra blocks side by side
    n_strides: int = 0         # halvings of the time axis, at least 3 (0: set from the window length)
    virtual_sensors: int = 0   # learned combinations of the sensors, per map (0: set from the channel count)
    residual: bool = True      # shortcuts in the two stem blocks
    attention_pool: bool = False  # ablation: one attention weighting over time instead of global max
    dropout: float = 0.3       # dropout on the encoder's output, going into sensor fusion
    separable_fusion: bool = False  # ablation: one sensor matrix shared by all maps, then one map-mixing matrix
    map_mixing: bool = False   # ablation: after per-map fusion, mix the maps within each virtual sensor
    mean_pool: bool = False    # ablation: concatenate the mean over time to the global max
    sensor_dropout: float = 0.0  # ablation: randomly remove whole sensors going into fusion, during training
    view_pool: str = "max"     # multi_scale pooling: "max" (both views), "mixed" (short max, long mean), "mean"
    dropout_site: str = "fusion"  # where dropout acts: "fusion" (encoder output) or "pooled" (classifier input)
    fusion_scale: float = 1.0  # multiplies the automatic number of fused features (and its cap)
    max_fused: float = MAX_FUSED_FEATURES  # cap on fused features per view; 32 (proposed) gives r <= 4, which
    #   shrinks fusion and classifier on many-channel datasets where the wide fusion overfits (docs/scaling-rule.md)
    early_short: bool = False  # multi_scale: take the short view after stem 2 (T/4), before the third stride
    fine_blocks: int = 0       # extra blocks at T/4 after stem 2, before the third stride (identity shortcut)
    fine_mix: bool = False     # fine blocks: full mixing blocks (True) or depthwise-only (False)
    short_after: int = 0       # multi_scale: extra (unstrided) mixing blocks before the short view is taken
    dilate: bool = False       # dilations 2, 4, ... in the extra (unstrided) mixing blocks: longer context, same cost

    def __post_init__(self) -> None:
        if self.kernel % 2 == 0:
            raise ValueError("kernel must be odd so strided convs and shortcuts stay aligned")
        if self.n_mix < 1:
            raise ValueError("n_mix must be >= 1 (the first mixing block does the third stride)")
        if self.n_strides != 0 and self.n_strides < MIN_EXPLICIT_STRIDES:
            raise ValueError(f"n_strides must be 0 (automatic) or >= {MIN_EXPLICIT_STRIDES}")
        if self.view_pool not in ("max", "mixed", "mean"):
            raise ValueError("view_pool must be max, mixed, or mean")
        if self.view_pool != "max" and not self.multi_scale:
            raise ValueError("view_pool applies to the two multi_scale views; use mean_pool without multi_scale")
        if self.early_short and not self.multi_scale:
            raise ValueError("early_short moves the short view, so it needs multi_scale")
        if self.short_after < 0 or (self.short_after > 0 and not self.multi_scale):
            raise ValueError("short_after must be >= 0 and needs multi_scale")
        if self.multi_scale and self.short_after >= self.n_mix - 1:
            raise ValueError("short_after must leave at least one extra block between the short and the long view")
        if self.fine_blocks < 0:
            raise ValueError("fine_blocks must be >= 0")
        if self.fine_mix and not self.fine_blocks:
            raise ValueError("fine_mix sets the type of the fine blocks, so it needs fine_blocks >= 1")
        if self.early_short and self.short_after:
            raise ValueError("early_short and short_after both place the short view; use one")
        if self.dropout_site not in ("fusion", "pooled"):
            raise ValueError("dropout_site must be fusion or pooled")
        if self.fusion_scale <= 0:
            raise ValueError("fusion_scale must be > 0")
        if self.max_fused < self.width:
            raise ValueError("max_fused must allow at least one virtual sensor (>= width)")
        for name in ("dropout", "sensor_dropout"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.map_mixing and self.separable_fusion:
            raise ValueError("separable_fusion already mixes maps, so it cannot be combined with map mixing")
        if self.multi_scale and self.n_mix < 2:
            raise ValueError("multi_scale needs n_mix >= 2, so there is a longer view to pool beside the short one")
        if self.multi_scale and (self.mean_pool or self.attention_pool):
            raise ValueError("multi_scale is only implemented with global max pooling")
        if self.mean_pool and self.attention_pool:
            raise ValueError("mean_pool adds to the global max, so it cannot be combined with attention_pool")
        if self.virtual_sensors < 0:
            raise ValueError("virtual_sensors must be >= 0 (0: automatic)")
        for name in ("stem_width", "width"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")

    def resolve(self, n_timesteps: int, n_channels: int) -> NanoHARConfig:
        """Fill in the automatic values for one input shape (reasoning and examples: docs/scaling-rule.md).

        n_strides keeps the time axis near TARGET_STEPS, so the receptive field stays a similar share of
        the window. With 3 s windows this compresses to about 6 Hz: 50 Hz data gets 3 strides (150 -> 19 steps),
        100 Hz data 4 (300 -> 19), and 20 Hz data the minimum of 3 (60 -> 7.5).

        The number of fused features per view grows with sqrt(n_channels), capped at max_fused: more sensors need
        more fused signals, but channels are largely redundant, so they need far fewer than one each.
        virtual_sensors follows from that total and the width, so changing the width leaves fusion the same size.
        Examples (width 8): 3 channels -> r = 2, 6 -> 3, 9 -> 4; 52 channels -> r = 10 with the old cap (120),
        r = 4 with max_fused=32. The classifier sees 2 views x 8 x r features, so the cap keeps it at <= 64 inputs
        instead of letting it grow with the channel count, which is where NanoHAR overfit on many channels.
        """
        strides = self.n_strides or min(MAX_STRIDES, max(MIN_STRIDES, round(math.log2(n_timesteps / TARGET_STEPS))))
        fused = self.fusion_scale * min(self.max_fused, FUSED_FEATURES_PER_ROOT_CHANNEL * math.sqrt(n_channels))
        sensors = self.virtual_sensors or min(n_channels, max(2, round(fused / self.width)))
        return replace(self, n_strides=strides, virtual_sensors=sensors)
