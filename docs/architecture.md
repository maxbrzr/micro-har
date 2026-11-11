# NanoHAR architecture, block by block

The running example is HAPT: one 3 s window at 50 Hz, so T = 150 time steps, D = 6 sensor channels and C = 12
classes. That gives 3 strides and 3 virtual sensors (see "Scaling with the input"). Tensors are laid out as
(batch, maps, time, sensors), and every temporal kernel is (k × 1), so it slides over time only and **the same
weights are applied to every sensor** until fusion. Each channel must be z-scored with training-set statistics.

Convolutions followed by BatchNorm have no bias. BN folds into the convolution before it at export, so the
counts below exclude it.

```text
Input                          (B, 150, 6)
Add map dimension              (B, 1, 150, 6)
1  Stem 1                      (B, 4, 75, 6)      receptive field  5 samples
2  Stem 2                      (B, 8, 38, 6)                      13
3  Mixing block (stride 2)     (B, 8, 19, 6)                      29   -> short view
4  Extra block (no stride)     (B, 8, 19, 6)                      61
5  Extra block (no stride)     (B, 8, 19, 6)                      93   -> long view

For each view:
6  Dropout 0.3 (training only) (B, 8, 19, 6)
7  Sensor fusion, shared       (B, 24, 19, 1)
8  BatchNorm, one per view     (B, 24, 19, 1)
9  Max over time               (B, 24)

10 Concatenate both views      (B, 48)
11 Linear classifier           (B, 12)
```

Totals: 1,152 parameters and 71.6k MACs, against LITEWAY-Light's 1,731 and 131.8k.

---

## 1. Stem 1: ordinary conv, stride 2, residual

`(B, 1, 150, 6) → (B, 4, 75, 6)` · 24 params · 10.8k MACs · `layers.ConvStem`

A 1 → 4 conv with kernel 5 and stride 2, then BN and ReLU, plus a strided 1×1 shortcut with BN. With one input
map, a depthwise-separable conv would learn one filter and output scaled copies of it, so this one block is a full
conv: it learns 4 independent filters on the raw signal. Striding here makes every later block run on half the data.

## 2. Stem 2: depthwise-separable, stride 2, residual

`(B, 4, 75, 6) → (B, 8, 38, 6)` · 84 params · 19.2k MACs · `layers.DWSep(residual=True)`

A 5-tap filter per map with stride 2, a 1×1 conv from 4 to 8 maps, BN, ReLU and a strided shortcut. Its output is
the largest activation in the model (8 × 38 × 6 values, 1.8 KB in int8), the same size as LITEWAY-Light's.

## 3. Mixing block: depthwise-separable, stride 2 (short view)

`(B, 8, 38, 6) → (B, 8, 19, 6)` · 104 params · 11.9k MACs · `layers.DWSep`

The same operation without a shortcut. The 8×8 1×1 conv combines maps, which LITEWAY-Light's refinement blocks do
not. Each output step now sees 29 raw samples (0.58 s at 50 Hz). **This output is kept as the short view:** brief
events, such as a sit-to-stand transition, produce sharp peaks here.

## 4–5. Extra mixing blocks, no stride (long view)

`(B, 8, 19, 6) → (B, 8, 19, 6)` · 104 params and 11.9k MACs each · `layers.DWSep`

Two more blocks of the same kind at the same resolution. Each adds 32 samples of view, to 61 and then 93 samples
(1.9 s), as long as LITEWAY-Light's. **The output is the long view:** sustained motion, such as a walking cycle or a
fall sequence. `n_mix` sets the number of mixing blocks (3 here: one strided, two extra).

On UniMiB-SHAR, where the single-view model underfit, adding these blocks raised pooled macro-F1 from 44.8 to 52.6
(3 seeds). On HAPT the long view alone cost 1.7 points, almost all in the transition classes, which is why the short
view is pooled beside it.

## 6–8. Sensor fusion at every time step, shared by both views

`(B, 8, 19, 6) → (B, 24, 19, 1)` per view · 144 params · 2.7k MACs per view · `layers.SensorFusion`

Dropout (0.3, training only) first, then a (1 × D) conv with `groups=8`: each of the 8 maps gets its own 3 weighted
combinations of the 6 sensors, computed while time is still resolved, so the model can use how channels relate at the
same moment. Both views use **the same weights**, so the second view adds compute but no parameters.

Each view gets **its own BatchNorm** (`fusion.bn` for the short view, `long_bn` for the long view). The views differ in
scale, and a single shared running average fits neither at test time; sharing it cost about 18 points on UniMiB-SHAR
before it was fixed.

No ReLU follows, so signed combinations reach the max. Fusion costs width × virtual sensors = 24 parameters per
channel, against about 168 for LITEWAY-Light and 8,000 for CNN-HAR, and runs on 19 time steps rather than LITEWAY-
Light's 38.

Optional variants (all off by default and measured on the earlier single-view model): `map_mixing`,
`separable_fusion`, `mean_pool`, `attention_pool`, `sensor_dropout`. None gave a reliable gain.

## 9. Global max over time, per view

`(B, 24, 19, 1) → (B, 24)` per view · 0 params

Each fused signal keeps its highest value over the window: whether a pattern occurred anywhere. Attention and mean
pooling were tested and did not beat it.

## 10–11. Classifier on both views

`(B, 48) → (B, 12)` · 588 params · 0.6k MACs · `model.classifier`

The 24 short-view peaks and 24 long-view peaks are concatenated, so the classifier weighs brief events against
sustained patterns directly. `NanoHAR.features()` returns this 48-value embedding.

---

## Scaling with the input

Two values are set from the input shape, unless given explicitly (`NanoHARConfig.resolve`):

- **`n_strides` follows T.** It keeps about 19 time steps after downsampling: `round(log2(T / 19))`, limited to 3-4.
  Because the strides follow the window length, the views cover about the same share of the window at any sampling
  rate (about 20% and 60% with three mixing blocks).
- **`virtual_sensors` follows D and the width.** Fused features are `11 * sqrt(D)`, at most 120, and
  `virtual_sensors` is that divided by `width`, rounded, at least 2 and at most D.

| Input | n_strides | virtual_sensors | Short / long view |
|---|---|---|---|
| 6 ch, 150 steps (HAPT) | 3 | 3 | 29 / 93 samples |
| 3 ch, 150 steps (UniMiB-SHAR) | 3 | 2 | 29 / 93 |
| 52 ch, 300 steps (PAMAP2) | 4 | 10 | 61 / 189 |

These rules are design choices fitted on a handful of datasets.

---

## Deployment notes

- **Activations:** ReLU only, with an int8 kernel in TFLite Micro with CMSIS-NN.
- **Peak activation memory** is at stem 2 and equals LITEWAY-Light's in int8. Holding the short view during the
  extra blocks (0.9 KB on HAPT) does not raise it.
- **Fusion** is a grouped convolution; it should export as a depthwise convolution with channel multiplier
  `virtual_sensors`, likely on a slower generic kernel. It is under 10% of the MACs.
- **Latency:** HARena found MCU energy per inference tracks latency almost exactly (ρ = 0.999), so measure latency on
  the target board, not MACs.
