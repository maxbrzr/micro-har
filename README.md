# NanoHAR

NanoHAR is a sensor-based human activity recognition (HAR) model for microcontrollers. It aims to be
**smaller than LITEWAY-Light** and **more accurate than it**. It gets there by spending a tiny
budget the way CNN-HAR, the most accurate model in the HARena benchmark, spends a large one.

> **Status:** architecture, cost model and tests are implemented. Accuracy has **not been measured yet**.
> "Smaller" holds by construction (see below); "more accurate" is the hypothesis to test.

## Motivation

HARena (2026) evaluates 16 HAR architectures on 29 datasets:

| | Mean test macro-F1 (3 s windows) | MCU latency vs LITEWAY-Light | Fits on MCU |
|---|---|---|---|
| CNN-HAR (2015) | 74.4 (best mean rank) | 25.9x | 17/29 |
| LITEWAY-Light (2026) | 72.5 | 1x | 29/29 |

Breaking LITEWAY-Light down by component (`nano_har.cost`) shows where its budget goes:

- **52-71% of parameters and ~45% of MACs:** the 1x1 sensor-fusion projection (8·D → 16). It runs at
  every time step and is applied twice.
- **~28% of MACs:** four depthwise-only blocks that never mix feature maps.

CNN-HAR does the opposite. It mixes feature maps in every layer (50 → 40 → 20 maps), summarizes each
sensor over the whole window, and fuses sensors **once** with a learned sensor-specific layer.

NanoHAR keeps LITEWAY-Light's efficiency tools (strided depthwise-separable convs, early downsampling,
attention pooling, no recurrence) and reallocates the budget to CNN-HAR's structure.

## Architecture

Shapes and costs for one 3 s window at 50 Hz (T = 150) with D = 9 channels and C = 12 classes:

| # | Block | Output (maps × time × sensors) | Params | MACs | Origin |
|---|---|---|---|---|---|
| 1 | Stem 1: ordinary k5 conv, stride 2, residual | 4 × 75 × 9 | 24 | 16.2k | LITEWAY stem, made full-rank |
| 2 | Stem 2: depthwise-separable k5, stride 2, residual | 8 × 38 × 9 | 84 | 28.7k | LITEWAY |
| 3 | Mixing block: depthwise-separable k5, stride 2, 8 → 8 mix | 8 × 19 × 9 | 104 | 17.8k | CNN-HAR idea |
| 4 | Tied-gate highway: σ(z)·tanh(z) + (1−σ(z))·x | 8 × 19 × 9 | 96 | 15.0k | LITEWAY SCTM, per sensor |
| 5 | Sensor pooling: attention + max over time | 16 × 9 | 8 | 2.7k | CNN-HAR + LITEWAY |
| 6 | Shared squeeze 16 → 4, flatten | 36 | 64 | 0.6k | low-rank factor |
| 7 | Unification: dropout → linear 36 → 16 → ReLU | 16 | 592 | 0.6k | CNN-HAR, low rank |
| 8 | Classifier | 12 | 204 | 0.2k | |
| | **Total** | | **1,176** | **81.8k** | |

Blocks 1-6 reuse the same weights for every sensor, so their parameter count does not depend on the
number of channels. Only blocks 7-8 do: +64 parameters per channel, versus ~168 for LITEWAY-Light and
~8,000 for CNN-HAR.

The model uses only ReLU, sigmoid and tanh, which all have int8 kernels in TFLite Micro / CMSIS-NN. In
HARena, LITEWAY-Light's LeakyReLU and ELU stay in float32 after quantization, which raises its MCU RAM
above the larger LITEWAY.

[docs/architecture.md](docs/architecture.md) explains every block in detail.

## Estimated cost vs. the references

Output of `nano-har-cost`. BN and elementwise ops are excluded for all models. These are estimates of
work, not measured latency.

| Input | Model | Params | MACs | vs LITEWAY-Light |
|---|---|---|---|---|
| 6 ch, 3 s @ 50 Hz | CNN-HAR | 63.6k | 4.87M | 41x / 37x |
| | LITEWAY-Light | 1,533 | 132k | 1x / 1x |
| | **NanoHAR** | **882** | **55k** | **0.58x / 0.41x** |
| 9 ch, 3 s @ 50 Hz | CNN-HAR | 90.0k | 7.31M | 40x / 37x |
| | LITEWAY-Light | 2,235 | 196k | 1x / 1x |
| | **NanoHAR** | **1,176** | **82k** | **0.53x / 0.42x** |
| 45 ch, 3 s @ 25 Hz | CNN-HAR | 381k | 16.5M | 45x / 34x |
| | LITEWAY-Light | 8,514 | 486k | 1x / 1x |
| | **NanoHAR** | **3,599** | **213k** | **0.42x / 0.44x** |
| 77 ch, 3 s @ 30 Hz | CNN-HAR | 636k | 35.5M | 46x / 35x |
| | LITEWAY-Light | 13,857 | 1.00M | 1x / 1x |
| | **NanoHAR** | **5,630** | **434k** | **0.41x / 0.43x** |

## Usage

```bash
uv sync                     # installs torch
uv run pytest               # cost-model tests always run; model tests need torch
uv run nano-har-cost        # cost table; e.g. nano-har-cost -T 120 -D 18 -C 12 --rank 8
```

```python
import torch
from nano_har import NanoHAR, NanoHARConfig, count_parameters

model = NanoHAR(n_channels=9, n_classes=12)        # input (B, T, D) or (B, 1, T, D)
logits = model(torch.randn(32, 150, 9))           # (32, 12)
print(count_parameters(model))                    # 1176 (BN excluded; it folds at export)

variant = NanoHAR(9, 12, NanoHARConfig(rank=8), n_mix=2)   # config + keyword overrides
```

Channels must be z-scored with training-set statistics, since all sensors share the encoder filters.

## Training

`nano-har-train` trains one model on HAPT (6 channels, 12 classes, 50 Hz) with the har-benchmarking
protocol: 10 subject-independent folds, normalization from each fold's training set, AdamW (lr 1e-3,
weight decay 1e-4), cosine annealing, class-weighted cross-entropy, batch 64, up to 100 epochs, and
early stopping on validation macro-F1 (patience 10) with the best weights restored.

```bash
uv run nano-har-train --model nano-har
```

```bash
uv run nano-har-train --model liteway-light --splits 0-2 --window-time 2 --device cpu
```

`--model` is `cnn-har`, `liteway-light` or `nano-har`. HAPT is downloaded to `--datasets-dir` (default
`datasets/`) on first use. Each run writes `result.json` and one checkpoint per fold to
`runs/<model>_<dataset>_seed<seed>_window<seconds>s/`. Re-running the same command skips finished folds;
`--override` starts fresh. See `nano-har-train --help` for all options.

## Configuration and planned ablations

| Field | Default | Ablation question |
|---|---|---|
| `full_stem` | `True` | Ordinary conv vs depthwise-separable stem 1 (rank-1 filter bank, as LITEWAY) |
| `n_mix` | `1` | More unstrided mixing blocks at T/8 (+~15k MACs each at 9 ch) |
| `width` / `stem_width` | `8` / `4` | Map count; the 1×1 mixing cost grows quadratically |
| `rank` | `4` | Fusion capacity; `rank=8` is still smaller than LITEWAY-Light everywhere |
| `unify` | `16` | Hidden units of the unification layer |
| `gate` | `True` | Does per-sensor temporal gating help? |
| `dw_act` | `False` | BN + ReLU between depthwise and pointwise (MobileNet v1) |
| `antialias` | `False` | Average before striding in the shortcuts (high-rate datasets) |

Also worth comparing: per-sensor summary then fusion (NanoHAR) vs fusion at every time step (LITEWAY).
NanoHAR cannot learn timing relationships *between* sensors. CNN-HAR shares that limitation, but it
should be checked first on datasets with few channels.

## Validation plan

1. Add NanoHAR to the HARena / WHAR models pipeline. Train with HARena's protocol (AdamW, lr 1e-3,
   cosine, weight decay 1e-4, batch 64, ≤100 epochs, early stopping on validation macro-F1), with
   subject-independent folds and 2 s and 3 s windows.
2. Compare mean test macro-F1 and mean rank against LITEWAY-Light, TinierHAR and CNN-HAR on **≥10
   datasets** spanning both channel groups (< 9 and ≥ 9). HARena shows 2-4 datasets do not give a stable
   ranking.
3. Export with 8-bit static quantization to TFLite Micro + CMSIS-NN and measure latency, peak RAM,
   flash and energy on the MCU. MAC counts do not replace measurement.
4. Optional, reported separately because it changes the training protocol: knowledge distillation from
   a trained CNN-HAR teacher, and sensor-channel dropout.

## References

- J. B. Yang et al. *Deep Convolutional Neural Networks on Multichannel Time Series for Human Activity
  Recognition.* IJCAI 2015. (CNN-HAR)
- D. Nshimyimana et al. *LITEWAY: LIghtweight HAR via Temporal Efficient highWAY.* ISWC 2026.
  Code: https://github.com/dominique-nshimyimana/liteway
- *HARena: A Living Benchmark for Sensor-Based Human Activity Recognition on Resource-Constrained Edge
  Devices.* 2026 (under review).
