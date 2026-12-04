# MicroHAR

MicroHAR is a convolutional model for sensor-based human activity recognition (HAR) on microcontrollers. It was
designed with a cost model of the int8 CMSIS-NN kernels on the Arm Cortex-M33 of an nRF5340, not with MAC counts:
the cost per MAC depends on the kernel and the layer shape, and much of the time goes to operators with few MACs.
MicroHAR therefore uses only operators with optimized kernels and views each window at two time scales, a short view
for brief events (transitions, falls) and a long view for sustained motion.

This repository holds the model, the training and evaluation pipeline, the baselines, the kernel cost model and
the MCU deployment and measurement code behind the MobiSys 2027 submission.

## Results

16 datasets, 3 s windows, subject-independent folds, 3 seeds. Latency, RAM and flash are measured on the nRF5340
(int8, TFLite Micro + CMSIS-NN, 128 MHz) and given as geometric means over the datasets.

| | Mean macro-F1 | vs MicroHAR |
|---|---|---|
| **MicroHAR** | **80.6** | |
| TinierHAR (most accurate baseline) | 80.3 | 6.3x the latency, 12x the peak RAM |
| LITEWAY-Light (fastest baseline) | 79.0 | 2.65x the latency |

The kernel cost model predicts the kernel latency of unseen models with a median error of 4.5 %, against 46 % for
MACs. Details, per-dataset numbers and every decision are logged in [docs/notes/findings.md](docs/notes/findings.md).

## Models

| `--model` | What it is |
|---|---|
| `micro-har+full_mix=true,stem1_linear=false` | **MicroHAR** as in the paper: full k x 1 convolutions in the mixing blocks, ReLU after Stem 1 |
| `micro-har+stem1_linear=false` | MicroHAR-Fast: depthwise-separable mixing blocks |
| `micro-har` | The `MicroHAR` class defaults (separable, linear Stem 1), the base for both specs above |
| `nano-har` | NanoHAR, the predecessor MicroHAR is built on (stem shortcuts, square-root fusion rule) |
| `cnn-har`, `liteway-light`, `liteway`, `tinierhar`, `tinyhar`, `mlp-har`, `random-forest` | Baselines as released |

`scripts/paper_models.py` holds the two paper specs. MicroHAR differs from NanoHAR in two ways, both from the
on-device measurements: no stem shortcuts (about 40 % of NanoHAR's latency), and the fusion width r is 2 below
4 channels and 4 otherwise, because CMSIS-NN runs depthwise convolutions with multiplier 4 on its fast path.

```
input            (B, 1, T, D)       window as a one-map image: time x sensor axes
stem 1           (B, 4, T/2, D)     ordinary k5 conv, stride 2, ReLU
stem 2           (B, 8, T/4, D)     k5, stride 2, ReLU
mixing blocks    (B, 8, T', D)      one per further stride, then two more without stride
                                      short view after the strided ones, long view after the last
sensor fusion    (B, 8*r, T', 1)    per view, shared weights: r combinations of the sensor axes per map
global max       (B, 2*8*r)         over time, both views side by side
classifier       (B, n_classes)
```

Every block maps to one CMSIS-NN operator with BN folded and ReLU fused. The deployed model uses a folded memory
layout; see [docs/notes/architecture-next.md](docs/notes/architecture-next.md) and [docs/architecture.md](docs/architecture.md)
(NanoHAR).

## Usage

```bash
uv sync                     # installs torch
uv run pytest               # cost-model tests always run; model tests need torch
uv run micro-har-cost        # cost table; e.g. micro-har-cost -T 120 -D 18 -C 12 --virtual-sensors 3
```

```python
import torch
from micro_har import MicroHAR, count_parameters

model = MicroHAR(n_channels=9, n_classes=12, n_timesteps=150, full_mix=True, stem1_linear=False)
logits = model(torch.randn(32, 150, 9))           # input (B, T, D) or (B, 1, T, D) -> (32, 12)
print(count_parameters(model))                    # 2100 (BN excluded; it folds at export)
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
uv run micro-har-train --model micro-har+full_mix=true,stem1_linear=false
```

```bash
uv run micro-har-train --model liteway-light --splits 0-2 --window-time 2 --device cpu
```

`--model` is any key from the table above. HAPT is downloaded to `--datasets-dir` (default
`datasets/`) on first use. Each run writes `result.json` and one checkpoint per fold to
`runs/<model>_<dataset>_seed<seed>_window<seconds>s/`. Re-running the same command skips finished folds;
`--override` starts fresh. See `micro-har-train --help` for all options.

Each run also appends to `train.log` in its folder: settings, one line per epoch, fold results and any error.

### Variants and ablations

`micro-har` and `nano-har` take options as `micro-har+field=value,field=value`, with any field of `NanoHARConfig`
(`src/micro_har/config.py`). Each variant trains into its own folder:

```bash
uv run micro-har-train --model micro-har+full_mix=true,stem1_linear=false,multi_scale=false --seed 1
```

### Comparing models

`micro-har-eval` scores every model the same way. For each seed it sums the test confusion matrices of all
folds, computes each class's F1 from those counts, and averages the classes that occur; seeds are averaged
last. Uncertainty comes from a paired bootstrap over subjects, with Holm-adjusted p-values when several
models are compared with one baseline. It refuses to compare runs that differ in training protocol, seeds or
test windows. The per-fold mean is shown as a secondary number only.

```bash
uv run micro-har-eval --dataset hapt --seeds 0,1,2 --models liteway-light micro-har+full_mix=true,stem1_linear=false tinierhar
```

The first model is the baseline unless `--baseline` says otherwise.

## Training on the cluster

Sweeps of models x datasets x seeds can run as Slurm array jobs on HAICORE or bwUniCluster 3.0 (Hydra + submitit, optional dependency
group `cluster`). The runs have the same format as local ones. See [cluster/README.md](cluster/README.md).

## MCU measurements and paper figures

- `mcu/tflm/` exports models to int8 TFLite and runs them as full TFLite Micro deployments on the nRF5340 DK;
  `mcu/ptq/` scores int8 post-training quantization; `mcu/forest/` is the int8 random-forest firmware.
- `src/micro_har/latency.py` is the kernel cost model, fitted with `mcu/fit_latency.py`.
- `scripts/paper_*.py` and `mcu/paper_mcu.py` write the paper's tables and LaTeX variables
  (`--paper-dir` points at the paper repository).

## Data release and dependencies

Run results, board measurements and the paper's MicroHAR checkpoints are too large for git and are released as
archives (DOI: TODO). Unpack them at the repository root; the paper scripts then find them where they expect:

```bash
tar xzf results.tar.gz       # runs/*/result.json, train.log
tar xzf board.tar.gz         # mcu/tflm_results/main: board results, int8 models
tar xzf checkpoints.tar.gz   # runs/<MicroHAR variants>/model_split_*.pt
```

`scripts/pack_release.py` builds these archives. The deployment pipeline (`mcu/tflm`, `mcu/ptq`) uses
[HARena](https://github.com/tk-king/HAR-Benchmarking) for TFLite export, int8 quantization and the TFLite Micro
firmware: clone it next to this repository as `../harena-benchmarking` (tested at commit `9082e70`) or set
`HARENA=<path>`.

## License

MIT, see [LICENSE](LICENSE).

## References

- J. B. Yang et al. *Deep Convolutional Neural Networks on Multichannel Time Series for Human Activity
  Recognition.* IJCAI 2015. (CNN-HAR)
- D. Nshimyimana et al. *LITEWAY: LIghtweight HAR via Temporal Efficient highWAY.* ISWC 2026.
  Code: https://github.com/dominique-nshimyimana/liteway
- *HARena: A Living Benchmark for Sensor-Based Human Activity Recognition on Resource-Constrained Edge
  Devices.* 2026 (under review).
