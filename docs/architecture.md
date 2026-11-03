# NanoHAR architecture, block by block

The running example is one 3 s window at 50 Hz: T = 150 time steps, D = 9 sensor channels,
C = 12 classes. Tensors are laid out as (batch, maps, time, sensors).

Every kernel is (k × 1): it slides along time only, and **the same weights are applied to every sensor
channel**. CNN-HAR and LITEWAY share this idea. It keeps the encoder's cost independent of the number of
channels. It requires each channel to be z-scored with training-set statistics; otherwise the shared
filters are dominated by whichever sensor has the largest units.

Convolutions followed by BatchNorm have no bias. When exported, BN folds into the convolution before it,
so the counts below exclude it.

---

## 1. Stem 1: ordinary conv, stride 2, residual

`(B, 1, 150, 9) → (B, 4, 75, 9)` · 24 params · 16.2k MACs · `layers.ConvStem`

- **Main path:** a 1 → 4 conv with kernel 5, stride 2 and padding 2, then BN and ReLU. Output step `t`
  reads raw samples `2t−2 … 2t+2` (100 ms at 50 Hz). Length: ⌊(150 + 4 − 5) / 2⌋ + 1 = 75.
- **Shortcut:** a strided 1×1 conv (1 → 4) plus BN. It takes every second raw sample and scales it 4 ways.
  The two paths are added, with no activation after the sum.

**Why stride here?** Halving the sequence at the first layer makes every later block run on half the
data or less.

**Why the shortcut?** It keeps the very narrow network easy to optimize. LITEWAY's ablation found
shortcuts help only in early layers: shortcuts everywhere gave 80.0 F1 at 1.3M MACs, versus 80.8 at
989k MACs for early-only.

**Why an ordinary conv, unlike LITEWAY-Light?** LITEWAY-Light uses depthwise conv → 1×1 conv here, with
no nonlinearity in between. With a single input map, that composes to

  mapᵢ = aᵢ · (f ∗ x) + const

so all 4 maps are scaled copies of *one* filtered signal (a rank-1 filter bank). The ordinary conv learns
4 independent filters, for example a smoother, a slope detector and band-passes. It costs about 7k extra
MACs here. Set `full_stem=False` to get the LITEWAY form for comparison.

**Aliasing.** The strided shortcut takes every second sample unfiltered, so content above 12.5 Hz (at
50 Hz) can fold into it. `antialias=True` averages pairs of samples before the 1×1 conv, at no parameter
cost.

## 2. Stem 2: depthwise-separable, stride 2, residual

`(B, 4, 75, 9) → (B, 8, 38, 9)` · 84 params · 28.7k MACs · `layers.DWSep(residual=True)`

- Each of the 4 maps gets its own 5-tap filter (stride 2). A 1×1 conv then expands 4 → 8 maps, followed
  by BN, ReLU and a strided 1×1 shortcut.
- This is the most expensive block (about 35% of the MACs), because the time axis is still long.
- What a feature now sees: 13 raw samples (0.26 s), with a new output step every 4 samples.

## 3. Mixing block: depthwise-separable with map mixing, stride 2

`(B, 8, 38, 9) → (B, 8, 19, 9)` · 104 params · 17.8k MACs · `layers.DWSep`

  outᵢ = ReLU( BN( Σⱼ Wᵢⱼ · (fⱼ ∗ mⱼ) ) )

- Every input map is filtered by its own 5-tap filter `fⱼ` (stride 2). An 8×8 matrix `W` then makes
  each output a weighted combination of all 8 maps.
- **This replaces LITEWAY-Light's four depthwise-only blocks** (192 params, about 55k MACs at T/4).
  Those blocks filter each map on its own, so after stem 2 the maps never interact until sensor fusion.
- The mixing block adds a second nonlinear stage that combines maps, as CNN-HAR does in every layer. For
  example, `ReLU(rising + high − 1)` fires only when the signal rises while already high.
- **Compared with a full conv:** a full 8 → 8 k5 conv costs 320 params and 320 MACs per position;
  depthwise-separable costs 104. The restriction is that each input map gets the same temporal filter
  whichever output it feeds.
- What a feature now sees: 29 raw samples (0.58 s at 50 Hz, about one basic movement), with a new step
  every 8 samples.
- **No shortcut:** the stride would need a projection, and late shortcuts did not help in LITEWAY.
- **On the MCU:** 62% of this block's MACs are a dense 1×1 conv. CMSIS-NN runs those far more efficiently
  per MAC than depthwise kernels, so latency should be lower than the MAC share suggests. This still has
  to be measured.
- **Knobs:**
  - `width`: the 1×1 cost grows quadratically.
  - `n_mix`: extra unstrided mixing blocks.
  - `dw_act`: BN + ReLU between the depthwise and 1×1 steps.

## 4. Tied-gate highway

`(B, 8, 19, 9) → (B, 8, 19, 9)` · 96 params · 15.0k MACs · `layers.TiedHighway`

  z = W · BN(dw₃(x)) + b  g = σ(z)  out = g · tanh(z) + (1 − g) · x

- A 3-tap per-map filter, then a 1×1 projection, gives z. The *same* z serves as both the candidate,
  tanh(z), and the gate, σ(z). This is LITEWAY SCTM-Full's tied projection.
- At every map, time step and sensor, the gate decides whether to transform the feature or pass it
  through unchanged. The carry path is the identity, which is cheaper than SCTM's projected carry.
- Unlike SCTM, it works **per sensor**. Sensors are combined later, once (blocks 6-7).
- This adds temporal modeling without recurrence. LITEWAY's ablation lists temporal modeling as
  essential, and HARena finds recurrent layers hurt on datasets with many channels.
- What a feature now sees: 45 raw samples (0.9 s).
- `gate=False` removes it for an ablation.

## 5. Sensor pooling: attention + max over time

`(B, 8, 19, 9) → (B, 16, 9)` · 8 params · 2.7k MACs · `layers.SensorPool`

- **Attention:** a 1×1 conv scores every time step. A softmax over time, run separately for each sensor,
  turns the scores into weights, and the features are averaged with them. This answers *when* the
  informative part of the window is.
- **Max:** the peak of each map over time, which answers *whether* a pattern occurred at all. CNN-HAR
  uses max pooling.
- The two are concatenated, giving 16 numbers per sensor.
- **Time is gone from here on.** Fusion therefore runs once per window, instead of at every time step
  as in LITEWAY-Light (38 steps here), where it takes about 45% of the MACs.
- **Trade-off:** NanoHAR cannot model timing relationships *between* sensors, for example the wrist
  moving just before the ankle. CNN-HAR has the same property and still ranks first in HARena.

## 6. Shared squeeze

`(B, 16, 9) → (B, 36)` · 64 params · 0.6k MACs · `model.squeeze`

- One 16×4 matrix, the same for every sensor, compresses each sensor's summary to `rank` = 4 numbers.
  The result is flattened to rank·D = 36 values.
- This is the first factor of a low-rank version of CNN-HAR's unification layer.

## 7. Low-rank unification

`(B, 36) → (B, 16)` · 592 params · 0.6k MACs · `model.unify`

- Dropout (0.2), then a 36 → 16 linear layer, then ReLU.
- **This is the only place with sensor-specific weights:** it learns that channel 3 is, say, a wrist
  gyroscope and which combinations of sensors matter.
- CNN-HAR's equivalent is 20·D → 400, about 8,000 parameters per channel and the reason it often does not
  fit an MCU with many channels. NanoHAR's factorization costs rank × unify = 64 per channel.
- `rank=8` doubles the fusion capacity and is still smaller than LITEWAY-Light on every benchmark shape.

## 8. Classifier

`(B, 16) → (B, 12)` · 204 params · 0.2k MACs · `model.classifier`

- A linear layer producing one logit per activity. `NanoHAR.features()` returns the 16-dimensional
  embedding before it, for example for distillation or per-user adaptation.

---

## Deployment notes

- **Activations:** ReLU, sigmoid and tanh only. All have int8 kernels in TFLite Micro with CMSIS-NN.
  LITEWAY-Light's LeakyReLU and ELU stay float32 after quantization, so the int8 and float copies of
  those tensors are both held in RAM (HARena, Appendix B.1).
- **Largest activation:** stem 2's output (8 × 38 × 9 ≈ 2.7k values, about 2.7 KB in int8). Peak RAM is
  roughly the input plus this tensor plus one intermediate.
- **`antialias=True`:** uses average pooling with `ceil_mode=True`. Check that the export path maps it to
  `AVERAGE_POOL_2D` with SAME padding.
- **Latency:** HARena found MCU energy per inference tracks latency almost exactly (ρ = 0.999), so
  measure latency on the target board, not MACs.
