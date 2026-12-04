# NanoHAR's scaling rule

NanoHAR adapts two sizes to its input: how often it halves the time axis (`n_strides`) and how wide sensor fusion is
(`virtual_sensors`, r). Both are set in `NanoHARConfig.resolve` (`src/micro_har/config.py`). This page explains what
the rule does, what it costs on the 16 paper datasets, and why we propose capping the fusion width
(`max_fused=32`). Evidence and run details are in [findings.md](findings.md) (sections 4 and 6).

Status: the cap is implemented as an option (`max_fused`, default 120 = old rule). The 3-seed test of `max_fused=32`
was mixed (findings.md, section 6.4): +2.8 on UP-Fall, but -2.4 on DSADS, -2.7 on UMAFall, -3.0 on PAMAP2. A cap of 32
is too narrow as a general rule. The softer cap `max_fused=48` (r <= 6) was then tested on 3 seeds (findings.md,
section 6.5): F1-neutral (16-dataset mean 73.31 -> 73.32, no significant change), wins 9 -> 8 by margins inside seed
noise, params 0.68 -> 0.60x LITEWAY-Light. It is the candidate default, pending variants A and B. It does not fix the
many-channel losses (HuGaDB stays 3 points behind at every r), so the argument "losses grow with the fusion width" in
section 3 is weaker than it looked: narrowing helped UP-Fall and MHEALTH only. Sections 2 and 3 below describe the 32
proposal as it was argued before these tests.

## 1. What the rule computes

```
n_strides = clamp(round(log2(T / 19)), 3, 4)                    # time axis
fused     = min(max_fused, 11 * sqrt(C))                         # fused features per view
r         = clamp(round(fused / 8), 2, C)                        # virtual sensors per map (8 maps)
```

- **Strides.** The two stems always halve time; the rule adds one or two strided mixing blocks so that about 19
  steps remain. With our 3 s windows, T = 3 s x sampling rate, so the rule is equivalent to
  `clamp(round(log2(f_s / 6.25 Hz)), 3, 4)`: compress to about 6 Hz, with at least 3 and at most 4 strides.
- **Fusion.** At every time step, each of the 8 maps forms r learned combinations of the C channels ("virtual
  sensors"). Both views (short and long) share these weights and are max-pooled, so the classifier sees 2 x 8 x r
  features. The width grows with sqrt(C) because channels are redundant (x/y/z of one sensor, several sensors on one
  body part): more channels need more fused signals, but far fewer than one each.

What it costs: the encoder (stems, mixing blocks) shares its weights across channels and costs about 600-700
weights for any C. Fusion costs 8 r C weights (about 11 C^1.5 under the old rule) and the classifier 16 r K. On
datasets with 23 or more channels, fusion and classifier are 88-94 % of all parameters, so the fusion rule decides
the model's size there.

## 2. The change: cap the fused features at 32 per view

Old rule: `max_fused = 120`. That cap only binds at C >= 119, so in practice r grew without limit (r = 10 at 52
channels). Proposed: `max_fused = 32`, so r is at most 4 and the classifier sees at most 64 features. Nothing changes
for C <= 9.

| dataset | C | K | Hz | strides | steps left | r old | r new | classifier inputs | params vs LW |
|---|---|---|---|---|---|---|---|---|---|
| WISDM | 3 | 6 | 20 | 3 | 7.5 | 2 | 2 | 32 -> 32 | 0.65 -> 0.65 |
| UniMiB-SHAR | 3 | 17 | 50 | 3 | 18.8 | 2 | 2 | 32 -> 32 | 0.74 -> 0.74 |
| HAPT | 6 | 12 | 50 | 3 | 18.8 | 3 | 3 | 48 -> 48 | 0.67 -> 0.67 |
| UTD-MHAD | 6 | 27 | 50 | 3 | 18.8 | 3 | 3 | 48 -> 48 | 0.85 -> 0.85 |
| USC-HAD | 6 | 12 | 100 | 4 | 18.8 | 3 | 3 | 48 -> 48 | 0.73 -> 0.73 |
| w-HAR | 7 | 9 | 250 | 4 | 46.9 | 4 | 4 | 64 -> 64 | 0.74 -> 0.74 |
| UCA-EHAR | 7 | 12 | 26 | 3 | 9.8 | 4 | 4 | 64 -> 64 | 0.75 -> 0.75 |
| UCI-HAR | 9 | 6 | 50 | 3 | 18.8 | 4 | 4 | 64 -> 64 | 0.54 -> 0.54 |
| Daphnet | 9 | 3 | 64 | 3 | 24.0 | 4 | 4 | 64 -> 64 | 0.47 -> 0.47 |
| MotionSense | 18 | 6 | 50 | 3 | 18.8 | 6 | **4** | 96 -> 64 | 0.53 -> **0.39** |
| MHEALTH | 23 | 13 | 50 | 3 | 18.8 | 7 | **4** | 112 -> 64 | 0.69 -> **0.43** |
| HuGaDB | 38 | 12 | 60 | 3 | 22.5 | 8 | **4** | 128 -> 64 | 0.62 -> **0.34** |
| UMAFall | 39 | 15 | 200 | 4 | 37.5 | 9 | **4** | 144 -> 64 | 0.75 -> **0.37** |
| UP-Fall | 42 | 11 | 20 | 3 | 7.5 | 9 | **4** | 144 -> 64 | 0.65 -> **0.32** |
| DSADS | 45 | 19 | 25 | 3 | 9.4 | 9 | **4** | 144 -> 64 | 0.75 -> **0.36** |
| PAMAP2 | 52 | 13 | 100 | 4 | 18.8 | 10 | **4** | 160 -> 64 | 0.71 -> **0.32** |

Over the 16 datasets: params 0.68 -> 0.54x LITEWAY-Light on average, MACs 0.56 -> 0.54x (fusion runs at T/8, so
it is a small share of MACs).

## 3. Why the cap is the right fix

1. **NanoHAR's losses grow with the fusion width.** Over the 16 datasets, NanoHAR wins 6 of 7 datasets with fewer
   than 9 channels (+2.2 points on average) but only 3 of 9 with 9 or more (-1.0). Larger r goes with larger losses
   (Spearman rho = -0.50), and three of the five datasets where NanoHAR overfits (lower training loss than
   LITEWAY-Light, higher validation loss) have 23 or more channels.
2. **The width that grows is the classifier input, not the fusion weights.** On PAMAP2, NanoHAR has fewer fusion
   weights than LITEWAY-Light (4,160 vs 6,656) but 160 max-pooled features going into the classifier against
   LITEWAY-Light's fixed 32. Max-pooled features are noisy (one peak per window), and a linear classifier on 160 of
   them, trained on a few thousand windows, overfits.
3. **Narrower fusion is better where it matters** (seed 0, one change each):
   - UP-Fall (42 channels): r = 4 gives 62.4 and r = 2 gives 63.9, against 59.5 with r = 9 and 60.7 for
     LITEWAY-Light. Standing rises from 63.5 to 81.8 (r = 2). The gap between validation and training loss shrinks
     (0.227 -> 0.166): less overfitting.
   - MHEALTH (23 channels): r = 4 gives 93.6 against 93.2 with r = 7, at 0.43x instead of 0.69x LITEWAY-Light's
     params. r = 2 is too narrow there (92.2; sitting and relaxing 85.4 -> 77.2), so the cap is 4, not 2.
4. **Few-channel datasets keep their width.** r = 2 on 3 channels and r = 3 on 6 channels belong to datasets
   NanoHAR wins. Going lower hurts: r = 2 on HAPT (6 channels) lost 2 points in an earlier run (78.1 vs 80.1, light
   variant). A flat cut (for example halving the rule) would also shrink these, which is why we cap instead.
5. **It matches what works for LITEWAY-Light.** LITEWAY-Light fuses into a fixed 32 features for any C and does well
   on many channels. The cap gives NanoHAR at most 32 fused features per view.
6. **It makes the efficiency claim stronger.** On 38-52 channels NanoHAR drops from 0.62-0.75x to 0.32-0.37x
   LITEWAY-Light's parameters.

## 4. Why the rest of the rule stays

- **Strides 3 to 4.** Two strides at low sampling rates (UP-Fall 20 Hz, UCA-EHAR 26 Hz) gave +0.2 and +1.1 points
  for 0.15-0.2x more MACs (relative to LITEWAY-Light), not worth it. All four datasets with 4 strides (USC-HAD, w-HAR,
  UMAFall, PAMAP2) are wins. More than 4 was never tested.
- **The lower bound r >= 2.** WISDM and UniMiB-SHAR (3 channels, r = 2) are wins.
- **No term for the number of classes K.** UTD-MHAD has 27 classes and wins with r = 3; LITEWAY-Light uses 32
  features for any K. K only enters the cost (classifier 16 r K weights, at most 64 K with the cap).
- **No term for the window length.** Every run uses 3 s windows, so there is no evidence either way. Writing the
  stride rule in Hz (section 1) keeps the architecture independent of the window length; a longer window then only
  means more time steps to max-pool.

## 5. Why this is a contribution of its own

Most HAR architectures are one fixed network: the same maps, strides, and fusion size for every dataset, and only
the sequence length and the input/output layers change with the data. As far as we know from the models we compare:

| model | what follows the input | what stays fixed |
|---|---|---|
| LITEWAY-Light | number of time steps; fusion input grows linearly with C (8C -> 16 projection) | maps, 2 strides, 32 fused features, blocks |
| CNN-HAR | fusion layer grows linearly with C (20C -> 400) | maps, pooling, layers |
| TinyHAR, DeepConvLSTM, TinierHAR (HARena suite) | sequence length, input channels | all hyperparameters (HARena trains one configuration for every dataset) |
| NanoHAR | **strides from the sampling rate and window, fusion width from the channels (sqrt, capped), both views' receptive fields in seconds follow from that** | encoder width, kernel |

When a fixed architecture meets a new dataset, its cost and its fit drift with the input: a 250 Hz window gets 5x
the time steps of a 50 Hz one, and 52 channels make the fusion 17x larger than 3 channels. NanoHAR instead derives its
shape from physical properties of the input (rate, window length, channel count) with a closed-form rule, so its
cost per window stays in a narrow band (0.32-0.85x LITEWAY-Light's params, 0.48-0.66x its MACs over 16 datasets) and
the time scales it sees stay comparable in seconds.

Our evidence that this level matters, from this project:
- The same architecture loses on many channels purely through the fusion width (section 3); capping it turns
  UP-Fall from a loss into a win at a third of the params.
- Datasets that end with too few time steps after downsampling (forced minimum of 3 strides at 20-26 Hz) lose more
  often; datasets at 200-250 Hz with 4 strides all win (findings.md, section 6).
- Receptive fields only make sense in seconds: 93 samples are 4.6 s at 20 Hz but 0.5 s at 200 Hz (findings.md, 4.3).

Positioning to check in the related work: adaptation in TinyML/HAR usually comes from searching a network per
dataset or per device (neural architecture search, hyperparameter tuning), which costs many training runs per
dataset. Scaling rules in vision (EfficientNet's compound scaling) scale depth, width, and resolution together with
a compute budget, not with properties of the input signal. A closed-form, input-derived rule that needs no search is
a distinct and cheap kind of adaptivity. Claims about other models must be verified before they go into the paper.

Possible paper framing: "NanoHAR is a family, not a single network: its shape follows from the sampling rate,
window length, and channel count, which keeps cost and time scales consistent across datasets without per-dataset
search." Candidate experiments to back it: cost of fixed vs adaptive NanoHAR across the 16 datasets; F1 of the
rule vs a fixed configuration (for example r = 10 everywhere, or 3 strides everywhere); the same dataset at two
window lengths or resampled rates.

## 6. Open questions

- The cap is untested on HuGaDB, UMAFall, DSADS, PAMAP2, and MotionSense; UMAFall and PAMAP2 are wins that must
  hold. The 3-seed run covers them.
- Counting channels is a proxy. The number of distinct sensors or body positions (PAMAP2: 3 IMUs plus heart rate and
  temperature in 52 channels; UP-Fall: 6 infrared sensors, EEG, and lux among 42) would be a better basis, but needs
  sensor metadata per dataset.
- The stride rule is still written in T; switching it to Hz changes nothing for 3 s windows and can wait until other
  window lengths are tested.
