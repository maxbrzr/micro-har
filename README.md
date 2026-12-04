# NanoHAR

NanoHAR is a sensor-based human activity recognition (HAR) model for microcontrollers. It aims to be
**smaller than LITEWAY-Light** and **more accurate than it**. It gets there by spending a tiny
budget the way CNN-HAR, the most accurate model in the HARena benchmark, spends a large one.

> **Status:** on HAPT and UniMiB-SHAR (3 seeds each), NanoHAR beats LITEWAY-Light by 2.7 and 1.9 points of pooled
> macro-F1 with about half its MACs. PAMAP2, MHEALTH and UMAFall have only been run with the earlier single-view
> design (`nano-har+multi_scale=false,n_mix=1`). Latency and int8 accuracy have not been measured on an MCU.

## Motivation

HARena (2026) evaluates 16 HAR architectures on 29 datasets:

| | Mean test macro-F1 (3 s windows) | MCU latency vs LITEWAY-Light | Fits on MCU |
|---|---|---|---|
| CNN-HAR (2015) | 74.4 (best mean rank) | 25.9x | 17/29 |
| LITEWAY-Light (2026) | 72.5 | 1x | 29/29 |

Breaking LITEWAY-Light down by component (`micro_har.cost`) shows where its budget goes:

- **52-71% of parameters and ~45% of MACs:** the 1x1 sensor-fusion projection (8·D → 16). It runs at
  every time step and is applied twice.
- **~28% of MACs:** four depthwise-only blocks that never mix feature maps.

CNN-HAR does the opposite. It mixes feature maps in every layer (50 → 40 → 20 maps) and fuses all sensors
**once**, at every time step, before a global max over time.

NanoHAR keeps that layout and makes each layer cheap: strided depthwise-separable convs replace full convs
and pooling, and a factorized fusion layer replaces the full one.

## Architecture

Shapes and costs for one 3 s window at 50 Hz (T = 150) with D = 9 channels and C = 12 classes:

| # | Block | Output (maps × time × sensors) | Params | MACs | Job |
|---|---|---|---|---|---|
| 1 | Stem 1: ordinary k5 conv, stride 2, residual | 4 × 75 × 9 | 24 | 16.2k | First 4 filters on the raw signal |
| 2 | Stem 2: depthwise-separable k5, stride 2, residual | 8 × 38 × 9 | 84 | 28.7k | Halves time, combines into 8 maps |
| 3 | Mixing block: depthwise-separable k5, stride 2 | 8 × 19 × 9 | 104 | 17.8k | Short patterns (29 samples); **short view** |
| 4 | Extra mixing block, no stride | 8 × 19 × 9 | 104 | 17.8k | Extends the view to 61 samples |
| 5 | Extra mixing block, no stride | 8 × 19 × 9 | 104 | 17.8k | Extends the view to 93 samples; **long view** |
| 6 | Sensor fusion at every time step, 4 combinations per map, shared by both views | 2 × (32 × 19) | 288 | 10.9k | Combines sensors; one BatchNorm per view |
| 7 | Global max over time, per view | 2 × 32 | 0 | 0 | Peaks of brief and of sustained patterns |
| 8 | Classifier on both views | 12 | 780 | 0.8k | |
| | **Total** | | **1,488** | **110.0k** | |

The short view keeps brief events, such as postural transitions, and the long view keeps sustained motion, such as a
walking cycle. Pooling both side by side gave the best results on HAPT and UniMiB-SHAR (3 seeds each). Shorter
contexts lost on UniMiB-SHAR, and the long view alone lost HAPT's transition classes.

The model adapts to its input. A longer window adds one strided block, so the views keep pace with the sampling
rate. More channels add fused features, about 11 times the square root of the channel count, and the number of
virtual sensors follows from that and the width. Over the shapes in the tests (2-160 channels, 30-1000 time steps) it
stays below LITEWAY-Light in MACs everywhere, and in parameters up to 19 classes; at 33 classes the doubled classifier
puts parameters 1-5% above it. These rules are design choices fitted on a handful of datasets.

The only activation is ReLU, which has an int8 kernel in TFLite Micro / CMSIS-NN. In HARena,
LITEWAY-Light's LeakyReLU and ELU stay in float32 after quantization, which raises its MCU RAM above the
larger LITEWAY.

[docs/architecture.md](docs/architecture.md) explains every block in detail.

## Estimated cost vs. the references

Output of `micro-har-cost`. BN and elementwise ops are excluded for all models. These are estimates of
work, not measured latency.

| Input | Model | Params | MACs | vs LITEWAY-Light |
|---|---|---|---|---|
| 6 ch, 3 s @ 50 Hz | CNN-HAR | 63.6k | 6.24M | 41x / 47x |
| | LITEWAY-Light | 1,533 | 132k | 1x / 1x |
| | **NanoHAR** | **858** | **71k** | **0.56x / 0.54x** |
| 9 ch, 3 s @ 50 Hz | CNN-HAR | 90.0k | 9.35M | 40x / 48x |
| | LITEWAY-Light | 2,235 | 196k | 1x / 1x |
| | **NanoHAR** | **1,488** | **110k** | **0.67x / 0.56x** |
| 45 ch, 3 s @ 25 Hz | CNN-HAR | 381k | 19.92M | 45x / 41x |
| | LITEWAY-Light | 8,514 | 486k | 1x / 1x |
| | **NanoHAR** | **6,415** | **321k** | **0.75x / 0.66x** |
| 77 ch, 3 s @ 30 Hz | CNN-HAR | 636k | 43.74M | 46x / 44x |
| | LITEWAY-Light | 13,857 | 1.00M | 1x / 1x |
| | **NanoHAR** | **11,286** | **701k** | **0.81x / 0.70x** |

## Usage

```bash
uv sync                     # installs torch
uv run pytest               # cost-model tests always run; model tests need torch
uv run micro-har-cost        # cost table; e.g. micro-har-cost -T 120 -D 18 -C 12 --virtual-sensors 3
```

```python
import torch
from micro_har import NanoHAR, NanoHARConfig, count_parameters

model = NanoHAR(n_channels=9, n_classes=12, n_timesteps=150)        # input (B, T, D) or (B, 1, T, D)
logits = model(torch.randn(32, 150, 9))           # (32, 12)
print(count_parameters(model))                    # 1488 (BN excluded; it folds at export)

variant = NanoHAR(9, 12, 150, NanoHARConfig(width=12), n_mix=2)   # config + keyword overrides
```

Channels must be z-scored with training-set statistics, since all sensors share the encoder filters.

## Training

`micro-har-train` trains one model with the same protocol for every architecture: up to 10 subject-independent
folds, 3 s windows and normalization from each fold's training windows. It uses AdamW (lr 1e-3, weight decay
1e-4), class-weighted cross-entropy and batch 64.

For each activity, 15% of the non-test windows are held out for validation: randomly chosen whole sessions, with
the last one cut to hit the target exactly. Training runs for at most 150 epochs. The learning rate halves after
every 5 epochs without a 0.1% improvement in validation loss, training stops after 15, and the weights with the
lowest validation loss are restored.

```bash
uv run micro-har-train --model nano-har
```

```bash
uv run micro-har-train --model liteway-light --splits 0-2 --window-time 2 --device cpu
```

`--model` is `cnn-har`, `liteway-light` or `nano-har`. HAPT is downloaded to `--datasets-dir` (default
`datasets/`) on first use. Each run writes `result.json` and one checkpoint per fold to
`runs/<model>_<dataset>_seed<seed>_window<seconds>s/`. Re-running the same command skips finished folds;
`--override` starts fresh. See `micro-har-train --help` for all options.

Each run also appends to `train.log` in its folder: settings, one line per epoch, fold results and any error.

### NanoHAR variants

`--model` also takes NanoHAR options as `nano-har+field=value,field=value`, with any field of
`NanoHARConfig`. Each variant trains into its own folder:

```bash
uv run micro-har-train --model nano-har+n_mix=2,residual=false --seed 1
```

### Comparing models

`micro-har-eval` scores every model the same way. For each seed it sums the test confusion matrices of all
folds, computes each class's F1 from those counts, and averages the classes that occur; seeds are averaged
last. Uncertainty comes from a paired bootstrap over subjects, with Holm-adjusted p-values when several
models are compared with one baseline. It refuses to compare runs that differ in training protocol, seeds or
test windows. The per-fold mean is shown as a secondary number only.

```bash
uv run micro-har-eval --dataset hapt --seeds 0,1,2 --models liteway-light cnn-har nano-har nano-har+n_mix=2
```

The first model is the baseline unless `--baseline` says otherwise.

## Training on the cluster

Sweeps of models x datasets x seeds can run as Slurm array jobs on HAICORE or bwUniCluster 3.0 (Hydra + submitit, optional dependency
group `cluster`). The runs have the same format as local ones. See [cluster/README.md](cluster/README.md).

## Configuration and planned ablations

A component stays only if removing it costs more than seed-to-seed noise in pooled macro-F1.

| Field | Default | Ablation question |
|---|---|---|
| `residual` | `True` | Do the two stem shortcuts earn their parameters? |
| `n_strides` | auto (3-4, from window length) | Time steps left near 19; set it to compare other depths |
| `multi_scale` | `True` | Pools the short view (before the extra blocks) and the long view side by side, sharing fusion weights. Needs `n_mix` ≥ 2 |
| `mix_residual` | `False` | Identity shortcut around each extra mixing block, so longer context adds to the short view instead of replacing it |
| `n_mix` | `3` | Mixing blocks after the strided ones; each extra one adds 32 samples of view at 3 strides. `n_mix=1,multi_scale=false` is the earlier single-view model |
| `map_mixing` | `False` | Keeps per-map sensor weights and adds map mixing within each virtual sensor |
| `mean_pool` | `False` | Adds the mean over time to global max, so brief peaks and sustained activity are both visible |
| `sensor_dropout` | `0.0` | Removes whole sensors during training, to reduce reliance on specific channels |
| `separable_fusion` | `False` | One sensor matrix shared by all maps, then one map-mixing matrix. Far fewer parameters, and adds map mixing |
| `virtual_sensors` | auto (fused features ≈ 11·√channels, divided by `width`) | Fusion capacity: +`width` params per channel for each extra one |
| `width` / `stem_width` | `8` / `4` | Map count; the 1×1 mixing cost grows quadratically |
| `kernel` | `5` | Temporal kernel of every conv |
| `dropout` | `0.3` | Dropout going into sensor fusion, as in LITEWAY-Light. Use `dropout=0` to remove it |
| `attention_pool` | `False` | Does global max explain the gains on short events? Uses one attention weighting over time instead |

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
