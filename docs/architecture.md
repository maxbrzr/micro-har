# NanoHAR architecture, block by block

The running example is one 3 s window at 50 Hz: T = 150 time steps, D = 9 sensor channels,
C = 12 classes, which gives 3 strides and 4 virtual sensors (see "Scaling with the input"). Tensors are laid out as (batch, maps, time, sensors).

NanoHAR follows CNN-HAR's layout: convolve each channel over time, fuse all sensors at every time step,
take the global maximum over time, classify. The layers are cheaper versions of CNN-HAR's. A component stays
only if removing it costs more than seed-to-seed noise in pooled macro-F1.

Temporal kernels are (k × 1), so **the same weights are applied to every sensor channel** until fusion.
This keeps the encoder's cost independent of the number of channels. Each channel must be z-scored with
training-set statistics; otherwise the shared filters are dominated by whichever sensor has the largest
units.

Convolutions followed by BatchNorm have no bias. When exported, BN folds into the convolution before it,
so the counts below exclude it.

---

## 1. Stem 1: ordinary conv, stride 2, residual

`(B, 1, 150, 9) → (B, 4, 75, 9)` · 24 params · 16.2k MACs · `layers.ConvStem`

A 1 → 4 conv with kernel 5 and stride 2, then BN and ReLU, plus a strided 1×1 shortcut with BN.

- **Why stride, not pooling:** halving the sequence at the first layer makes every later block run on half
  the data or less, and the conv doubles as the downsampler.
- **Why an ordinary conv:** with one input map, a depthwise conv followed by a 1×1 conv produces scaled
  copies of one filtered signal. The ordinary conv learns 4 independent filters.
- **Why a shortcut:** LITEWAY's ablation found shortcuts help in early layers only. `residual=False`
  removes both shortcuts for the ablation.

## 2. Stem 2: depthwise-separable, stride 2, residual

`(B, 4, 75, 9) → (B, 8, 38, 9)` · 84 params · 28.7k MACs · `layers.DWSep(residual=True)`

A 5-tap filter per map with stride 2, a 1×1 conv from 4 to 8 maps, BN, ReLU and a strided shortcut. This
is the most expensive block (about 42% of the MACs), because the time axis is still long.

## 3. Mixing block: depthwise-separable, stride 2

`(B, 8, 38, 9) → (B, 8, 19, 9)` · 104 params · 17.8k MACs · `layers.DWSep`

The same operation without a shortcut. The 8×8 conv combines maps, as CNN-HAR's full convs do. Each
output feature now sees 29 raw samples (0.58 s at 50 Hz), matching CNN-HAR's 30. `n_mix=2` adds an
unstrided block and extends this to 61 samples.

## 4. Sensor fusion at every time step

`(B, 8, 19, 9) → (B, 32, 19, 1)` · 288 params · 5.5k MACs · `layers.SensorFusion`

A (1 × D) conv with `groups=8`, then BN. Each of the 8 maps gets its own `virtual_sensors` = 4 weighted
combinations of the D sensors.

- **Before pooling, as in CNN-HAR.** The combinations are computed while time is still resolved, so
  the model can use how channels relate at the same moment, such as the direction of gravity or the phase
  between axes.
- **This is where channel count costs parameters:** width × virtual sensors = 32 per channel here. CNN-HAR's
  fusion is a full 20 → 400 map layer per channel, about 8,000 parameters per channel and 73% of its total
  on HAPT.
- **No ReLU after it:** the maps entering it are non-negative but the weights are signed, so the combination
  can be negative, and a ReLU followed by a max would discard windows whose combination never rises above
  zero.

Dropout (`dropout`, 0.3 by default) is applied to the encoder's output on its way into this block. It raised the
worst-subject score on both HAPT and PAMAP2 in one seed, and improved PAMAP2 overall.

**Map mixing option (`map_mixing=True`).** After per-map fusion, each virtual-sensor slot gets its own 8 → 8 matrix
that combines the maps, adding 64 parameters per slot. The following max can then detect patterns from different maps
occurring at the same moment. Its accuracy has not been measured yet.

**Separable option (`separable_fusion=True`).** One D → r matrix is shared by all maps, then one 8 → 8 matrix mixes
maps on each virtual sensor. It costs r·D + 64 parameters instead of 8·r·D, each virtual sensor means the same thing
for every map, and the map mixing lets the following max detect patterns that occur at the same moment. Maps lose
their individual sensor weights. Its accuracy has not been measured yet.

## 5. Global max over time

`(B, 32, 19, 1) → (B, 32)` · 0 params

Answers whether each pattern occurred anywhere in the window. CNN-HAR does the same.

`mean_pool=True` concatenates the mean over time to this max, doubling the classifier's input. It's an ablation:
max keeps brief events and the mean shows whether activity is sustained.

## 6. Classifier

`(B, 32) → (B, 12)` · 396 params · 0.4k MACs · `model.classifier`

A linear layer producing one logit per activity. `NanoHAR.features()` returns the embedding before it.

---

## Scaling with the input

Two values are set from the input shape, unless given explicitly (`NanoHARConfig.resolve`):

- **`n_strides` follows T.** It keeps about 19 time steps after downsampling: `round(log2(T / 19))`, limited to
  3-4. A fourth stride adds one more mixing block, so a 300-step window has a receptive field of 61 samples
  rather than 29. In seconds, that keeps the field about the same when the sampling rate doubles. Three strides
  is the minimum, because the third halves the cost of what follows without shrinking the receptive field.
- **`virtual_sensors` follows D.** The number of fused features is `11 * sqrt(D)`, at most 120, and `virtual_sensors` is that divided by `width`, rounded, at least 2 and at most D. Changing `width` therefore leaves fusion about the same size. Fusion cost was already
  linear in D, but its output width was fixed, so each channel got less capacity as D grew. The square root
  reflects that channels in a dataset are largely redundant, so fused signals should grow more slowly than
  channels.

| Input | n_strides | virtual_sensors |
|---|---|---|
| 6 ch, 150 steps (HAPT) | 3 | 3 |
| 52 ch, 300 steps (PAMAP2) | 4 | 10 |
| 77 ch, 90 steps | 3 | 12 |

These rules are design choices. Their accuracy effect still has to be measured.

---

## Deployment notes

- **Activations:** ReLU only, with an int8 kernel in TFLite Micro with CMSIS-NN. LITEWAY-Light's LeakyReLU
  and ELU stay float32 after quantization, so the int8 and float copies of those tensors are both held in
  RAM (HARena, Appendix B.1).
- **Largest activation:** stem 2's output (8 × 38 × 9 ≈ 2.7k values, about 2.7 KB in int8).
- **Latency:** HARena found MCU energy per inference tracks latency almost exactly (ρ = 0.999), so
  measure latency on the target board, not MACs.
