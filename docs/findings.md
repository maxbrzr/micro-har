# NanoHAR architecture findings (running log)

Living record of what we tested after the 16-dataset comparison, why, and what it showed. Meant as the source for the
paper's ablation and discussion sections. Add every finished experiment here, with numbers, and mark what is still
single-seed. Starting point and cross-dataset analysis: [weakness-analysis.md](weakness-analysis.md).

Conventions: pooled macro-F1 (%); "seed 0" = one seed, 10 folds; "3 seeds" = 30 folds. Differences with a 95 % interval
come from `nano-har-eval` (paired subject bootstrap). One-seed differences under about 1 point are within noise
(NanoHAR's seed sd: UCI-HAR 0.8, UniMiB-SHAR 1.3, HAPT 1.8). Cost = MACs / params relative to LITEWAY-Light (LW).
Training loss = mean over folds at the best epoch (class-weighted CE, dropout active).

## 1. Starting point

- 16 datasets, 3 seeds: NanoHAR wins 9, loses 7, mean 73.3 vs 72.9. Cost 0.47-0.85x params, 0.48-0.66x MACs.
- Losses split into underfitting (NanoHAR's training loss above LW's: UCI-HAR, UP-Fall) and overfitting (same or lower
  training loss, higher validation loss: UCA-EHAR, Daphnet, MHEALTH, HuGaDB, DSADS).
- Strength: transitions and brief events (+2.8 F1 per class over all datasets), long windows (wins all 4 datasets
  with 4 strides). Weakness: steady classes, especially static postures (-1.1).
- On HAPT the overall win comes only from the 6 transitions (+2 to +15); the 6 steady classes lose slightly.

## 2. Pooling and dropout (UCI-HAR, seed 0) — not the bottleneck

Hypothesis: global max pooling plus dropout before fusion biases training features (measured, see 2.1) and is a poor
statistic for steady signals.

| variant | F1 | train loss |
|---|---|---|
| LW | 96.0 | 0.049 |
| NanoHAR | 94.6 | 0.075 |
| `dropout_site=pooled` | 94.1 | 0.106 |
| `dropout_site=pooled,view_pool=mixed` | 93.9 | 0.093 |
| `view_pool=mixed` (short max, long mean) | 93.7 | 0.088 |
| `view_pool=mean` | 92.7 | 0.109 |
| `dropout=0.1` | 94.3 | 0.078 |

Every variant that smooths or regularizes more is worse, and training loss rises with every mean-pooled view. Less
dropout does not lower training loss either. Max pooling and dropout 0.3 before fusion stay.

### 2.1 Dropout bias of max pooling (measured, frozen HAPT checkpoints, seed 0, folds 0-2)

- Shift of pooled features, dropout on vs off (feature std units): max 0.41, mean 0.002.
- Class-dependent: static postures +0.53 to +0.93, walking -0.13 to +0.20, transitions -0.10 to -0.54.
- Adding the mean shift back at test time lowers F1 (73.6 -> 72.2), so no post-hoc correction.
- Real, but not what limits UCI-HAR (removing it does not help, see the table). Untested on the overfitting datasets.
- Scripts: `scripts/pooling_probe.py`, `scripts/bias_effect.py`.

## 3. Fusion wiring (UCI-HAR, seed 0) — not the bottleneck

LW fuses fewer features (32) than NanoHAR (64 here) but each sees all 8 maps x C channels; NanoHAR's features see one
map. Tested cross-map wiring without more width:

| variant | F1 | train loss | params | Sitting -> Standing / Standing -> Sitting |
|---|---|---|---|---|
| NanoHAR (per-map) | 94.6 | 0.075 | 1,098 | 12.3 / 9.8 % |
| `map_mixing` (per-map, then maps mixed per slot) | 94.7 | 0.072 | 1,354 | 9.2 / 12.4 % |
| `separable_fusion` (shared channel mix, then map mix) | 92.4 | 0.117 | 910 | 9.6 / 20.9 % |

Wiring changes which way sitting/standing errors go, not how well they separate. Per-map fusion stays.
`fusion_scale=2` was not run: it exceeds LW's parameters on 9 datasets.

## 4. Time resolution and receptive field — the lever

### 4.1 UCI-HAR, 3 seeds

| variant | what changes | F1 | vs NanoHAR (95 % CI) | train loss | MACs (UCI) |
|---|---|---|---|---|---|
| LW | everything at T/4 | 95.9 | +1.5 [+0.8, +2.3] | 0.054 | 1.00x |
| NanoHAR | 3 strides, views at T/8 | 94.3 | | 0.068 | 0.56x |
| `early_short` | short view taken at T/4 (unprocessed) | 93.9 | -0.4 [-1.3, +0.3] | 0.074 | 0.59x |
| `n_mix=2` | one T/8 block less, RF 1.2 s | 94.7 | +0.4 [-0.1, +0.9] | 0.070 | 0.47x |
| `n_strides=2,n_mix=2` | 1 mixing block at T/4 | 94.8 | +0.5 [-0.1, +1.1] | 0.069 | 0.52x |
| `n_strides=2` | 2 mixing blocks at T/4, RF 0.9 s | 95.2 | **+0.9 [+0.3, +1.5]** | **0.056** | 0.71x |

- Only processing at T/4 with two mixing blocks brings training loss to LW's level and recovers sitting/standing
  (89.5 / 90.3 vs NanoHAR 87.3 / 88.7, LW 89.6 / 90.7). The third stride discards posture detail before it is encoded.
- Seeing T/4 is not enough (`early_short`), one block at T/4 is not enough (`n_strides=2,n_mix=2`).
- Depth alone is ruled out: `n_mix=2` and `n_strides=2` both have 4 blocks and 994 params.
- Same final rate does not mean same need: PAMAP2 also ends at 6.25 Hz (4 strides) and NanoHAR wins there.

### 4.2 Does T/4 generalize? (`n_strides=2`, seed 0)

| dataset | NanoHAR | `n_strides=2` | note |
|---|---|---|---|
| UCI-HAR | 94.6 | 95.5 | see 4.1 |
| HAPT | 78.8 | 82.2 (+3.4, CI -0.1 to +6.8) | NanoHAR's weakest seed; transitions gain |
| UP-Fall | 59.5 | 59.7 | training loss rises (0.127 -> 0.143): different cause |
| UniMiB-SHAR | 55.1 | 51.6 (-3.5, CI -5.3 to -1.7) | training loss rises; transitions and falls lose |

Trade-off: one stride fewer gives resolution but halves the long view's receptive field (1.9 s -> 0.9 s), which
UniMiB-SHAR needs.

### 4.3 Getting resolution and context back (seed 0)

| variant | short / long view RF | UCI-HAR | UniMiB-SHAR | MACs (UCI / worst) |
|---|---|---|---|---|
| NanoHAR | 0.6 / 1.9 s (T/8) | 94.6 | 55.1 | 0.56 / 0.66x |
| `n_strides=2` | 0.26 / 0.9 s (T/4) | 95.5 | 51.6 | 0.71 / 0.88x |
| `n_strides=2,dilate=true` (dilations 2, 4) | 0.26 / 2.2 s | 95.3 | 53.2 | 0.71 / 0.88x |
| `n_strides=2,dilate=true,short_after=1` | 0.9 / 2.2 s | 94.9 | **55.1** | 0.71 / 0.88x |

- UniMiB-SHAR's -3.5 has two causes, about half each: missing long context (fixed by dilation, training loss back to
  1.046) and an unprocessed short view (fixed by `short_after=1`; standing up from lying 35.1 -> 49.7).
- UCI-HAR prefers the very local short view (sitting/standing best with the stem-2 tap).
- Net: the full T/4 design no longer breaks UniMiB-SHAR but gains only about 0.4 on UCI-HAR for 0.71x instead of
  0.56x MACs. Not worth it as is.

### 4.4 Cheaper fine processing before the third stride (seed 0)

Idea: keep views, fusion, and context at T/8; add one block at T/4 after stem 2 with an identity shortcut.
Short / long RF become 0.9 / 2.2 s.

| variant | block | params (UCI) | MACs (UCI / worst) | UCI-HAR | UniMiB-SHAR |
|---|---|---|---|---|---|
| NanoHAR | | 1,098 | 0.56 / 0.66x | 94.6 (train loss 0.075) | 55.1 (1.056) |
| `fine_blocks=1` (b) | depthwise k5 + BN + ReLU per map, LW-style | 1,138 | 0.63 / 0.74x | 94.7, +0.2 [-0.6, +1.0] (0.056) | **56.6, +1.5 [-0.5, +3.6]** (0.980) |
| `fine_blocks=1,fine_mix=true` (c) | full mixing block | 1,202 | 0.74 / 0.85x | 93.9, -0.6 (0.061) | 54.5, -0.6 (1.039) |

- b fits both datasets better (UCI-HAR training loss 0.056, as low as `n_strides=2`; UniMiB-SHAR best training and
  validation loss of all variants). UniMiB-SHAR gains mainly on falls and transitions (+2 to +7: falling forward,
  backward, with protection strategies, standing up from lying, going down stairs); lying down -3.6.
- On UCI-HAR the better fit does not reach the test set (+0.2): sitting +0.8, standing +0.3, still well below LW.
- c is worse on both and costs more. Map mixing at T/4 is not the missing piece; discarded.
- Under the efficiency-first goal: b costs +0.07x LW's MACs (about +13 % over NanoHAR) and 40 params. Worth it only
  if the gain holds over more datasets. Next: b on all 16 datasets, seed 0.

### 4.5 Architecture notes for the paper

- Why the views now make sense (if a T/4 variant is kept): same resolution, different context only (short ~ brief
  events, long ~ steady postures and gait).
- One dilated block at T/8 gives the same long-view RF as NanoHAR's two unstrided blocks (93 samples):
  `n_mix=2,dilate=true`, 0.47x MACs on UCI-HAR. Untested.
- Mixing block cost per step and channel: 40 (depthwise) + 64 (pointwise) MACs; the pointwise map mixing dominates.
  LW affords 4 blocks at T/4 because they are depthwise-only.

### 4.6 Where the MACs go (NanoHAR + b, UCI-HAR)

| component | share | note |
|---|---|---|
| stem 1 conv (1 -> 4 maps) | 11 % | needed: first features |
| stem 1 shortcut (1x1 conv) | 2 % | could be parameter-free (repeat input) |
| stem 2 depthwise + pointwise | 14 % | needed |
| **stem 2 shortcut (1x1 conv 4 -> 8)** | **9 %** | as expensive as stem 2's own pointwise; could be parameter-free |
| b: depthwise block at T/4 | 11 % | improves fit (4.4) |
| strided mixing block (third stride) | 14 % | needed |
| **2 unstrided mixing blocks** | **29 %** | one dilated block gives the same RF (93 samples) |
| fusion, both views | 9 % (PAMAP2 12 %, UP-Fall 18 %) | grows with channels |
| classifier | < 1 % | |

Rebalancing (cost model, MACs vs LW, mean over 16 datasets / worst):
NanoHAR 0.56 / 0.66x; + b 0.63 / 0.74x; **+ b with one dilated block instead of two (`fine_blocks=1,n_mix=2,dilate=true`)
0.55 / 0.64x**, fewer params than NanoHAR; same with parameter-free stem shortcuts about 0.48 / 0.57x.
RFs of `fine_blocks=1,n_mix=2,dilate=true`: short 0.9 s, long 2.2 s (same as b).

### 4.7 Rebalancing tested (seed 0)

| variant | MACs (mean / UCI) | UCI-HAR | train loss | UniMiB-SHAR | train loss |
|---|---|---|---|---|---|
| NanoHAR | 0.56 / 0.56x | 94.6 | 0.075 | 55.1 | 1.056 |
| b (`fine_blocks=1`) | 0.63 / 0.63x | 94.7 | **0.056** | **56.6** | **0.980** |
| bd: b + one dilated block instead of two | 0.55 / 0.54x | 94.5 (-0.1) | 0.074 | 54.0 (-1.1) | 1.048 |
| bd without stem shortcuts (`residual=false`) | 0.48 / 0.47x | 94.8 (+0.2) | 0.064 | 54.9 (-0.2) | 1.055 |

- Replacing the two T/8 blocks by one dilated block loses b's better fit on both datasets (training loss back to
  NanoHAR's level, UniMiB-SHAR -1.1). The second T/8 block matters, not only the receptive field.
- Removing the stem shortcuts does not hurt (bd without shortcuts is +0.3 / +0.9 over bd with them). The 1x1
  projection shortcuts cost 11 % of MACs for nothing measurable on these two datasets.
- Cost model: NanoHAR with `residual=false` 0.49 / 0.59x (mean / worst); b with `residual=false` 0.56 / 0.66x, i.e.
  exactly NanoHAR's cost (b's block replaces the shortcuts).

### 4.8 A and B on all 16 datasets (3 seeds, with cap 48 on the six many-channel datasets)

A = `residual=false`, B = `fine_blocks=1,residual=false`; both with `max_fused=48` where it binds (section 6.5).
Reference "C48" = NanoHAR with cap 48. Paired subject bootstrap vs NanoHAR (vs C48 on the capped six; MHEALTH
unpaired, different download).

| dataset | C | LW | NanoHAR | C48 | A | B | significant (Holm) |
|---|---|---|---|---|---|---|---|
| WISDM | 3 | 77.8 | 79.8 | = | 78.8 | 79.7 | |
| UniMiB-SHAR | 3 | 53.0 | 54.9 | = | 54.0 | 54.4 | |
| HAPT | 6 | 78.6 | 81.3 | = | 80.4 | 81.1 | |
| UTD-MHAD | 6 | 69.2 | 71.2 | = | 68.4 | 69.4 | |
| USC-HAD | 6 | 75.6 | 77.5 | = | 76.1 | 77.1 | A -1.4, p 0.034 |
| w-HAR | 7 | 69.3 | 77.2 | = | 76.6 | **71.8** | B -5.4, p 0.017 |
| UCA-EHAR | 7 | 56.8 | 53.4 | = | 52.4 | 51.8 | |
| UCI-HAR | 9 | 95.9 | 94.3 | = | 94.3 | 94.5 | |
| Daphnet | 9 | 65.6 | 62.7 | = | 62.5 | 64.7 | |
| MotionSense | 18 | 91.3 | 92.0 | = | 93.4 | 92.2 | |
| MHEALTH | 23 | 94.4 | 93.3 | 94.5 | 93.9 | 93.1 | |
| HuGaDB | 38 | 46.0 | 43.1 | 42.7 | 43.5 | 44.6 | B +1.9, p 0.027 |
| UMAFall | 39 | 58.0 | 59.0 | 57.9 | 59.2 | 59.7 | B +1.8, p 0.002 |
| UP-Fall | 42 | 60.4 | 58.2 | 60.1 | 59.3 | 59.1 | |
| DSADS | 45 | 91.0 | 90.4 | 90.3 | 89.2 | 89.9 | |
| PAMAP2 | 52 | 84.1 | 84.5 | 83.1 | 80.9 | 84.4 | |

| model | mean F1 | vs NanoHAR | wins vs LW | vs LW, C < 9 / C >= 9 | params vs LW | MACs vs LW |
|---|---|---|---|---|---|---|
| LITEWAY-Light | 72.92 | | | | 1 | 1 |
| NanoHAR | 73.31 | | 9 | +2.16 / -1.00 | 0.68x | 0.56x |
| C48 | 73.32 | +0.01 | 8 | +2.16 / -0.98 | 0.60x | 0.55x |
| A | 72.67 | -0.63 | 7 | +0.92 / -1.15 | 0.59x | 0.48x |
| B | 72.97 | -0.33 | 9 | +0.71 / -0.46 | 0.61x | 0.55x |

- **Stem shortcuts matter.** A (C48 minus the shortcuts) loses on 8 of 9 datasets with fewer than 18 channels
  (-0.9 on average there, USC-HAD significant). The seed-0 test in 4.7 picked UCI-HAR and UniMiB-SHAR; UCI-HAR is
  the one dataset where removing them is neutral. Lesson: UCI-HAR is a poor guard for architecture changes.
- **The fine block helps.** B - A isolates it: positive on 11 of 16, mean +0.29, and +3.5 on PAMAP2, +2.2 on
  Daphnet, +1.1 on HuGaDB. B is NanoHAR's best result on many channels so far (-0.46 vs LW instead of -1.0;
  significant gains on HuGaDB and UMAFall).
- **w-HAR is B's outlier** (-5.4, consistent over seeds 71.9 / 70.5 / 73.0 vs 79.6 / 76.8 / 75.3). Validation loss is
  unchanged (0.159 vs 0.149); the drop is in two rare classes (per-class F1 35 / 45 -> 13 / 28, LW 15 / 24), which
  move macro-F1 a lot on this dataset. Excluding w-HAR, B is -0.0 vs NanoHAR.
- **Verdict:** neither A nor B replaces NanoHAR. A is cheaper (0.48x MACs) but loses 0.6 points and two wins. B
  costs the same as C48 and trades few-channel accuracy (shortcuts) for many-channel accuracy (fine block). The
  untested combination is C48 + fine block with shortcuts kept (`fine_blocks=1`): 0.62x params, 0.62x MACs
  (0.55-0.69), about 13 % more MACs than C48. If the effects add, about +0.3 points.

## 5. Memory

- Peak activation memory is at stem 2 (input 2TC + output 2TC elements, about 4-6 TC bytes at int8), identical to LW
  (same stems): 5.4 KB (150 x 9), 62 KB (PAMAP2), 94 KB (UMAFall).
- The encoder never mixes channels and fusion is linear over channels, so the MCU could run the encoder per channel
  and accumulate fusion: peak about C times smaller (PAMAP2 ~60 KB -> ~3 KB). Not implemented.

## 6. Scaling rule: evidence and plan

Current rule: n_strides = clamp(round(log2(T / 19)), 3, 4); r = clamp(round(min(120, 11 sqrt(C)) / 8), 2, C).
With 3 s windows the stride rule targets ~6 Hz after downsampling. Fusion + classifier are 88-94 % of params for
C >= 23 (fusion ~ 11 C^1.5 weights, classifier 16 r K). The 120 cap never applies (needs C >= 119).

Evidence for caps (all 3 s windows):

| quantity | evidence | candidate bound |
|---|---|---|
| rate after strides | 2.5-3.3 Hz (WISDM, UP-Fall, UCA-EHAR, DSADS, forced by min 3 strides): 3 of 4 lose; 6.25 Hz: mixed; 12.5 Hz (UMAFall, w-HAR): both win; UCI-HAR fits better with processing at 12.5 Hz (4.1, 4.4) | >= ~5 Hz, i.e. allow 2 strides for 20-26 Hz data |
| strides | stems always stride twice; nothing tested above 4 | 2 to 4 |
| long-view RF | UniMiB-SHAR: 0.9 s -3.5, 1.9-2.2 s fine (4.2, 4.3) | >= ~2 s, at most the window |
| short-view RF | UniMiB-SHAR: 0.26 s loses transitions, 0.9 s fine; UCI-HAR slightly prefers short | ~0.5-1 s |
| r (virtual sensors) | r = 2 fine on 3 channels; larger r goes with losses (rho -0.50) and overfitting sets are mostly many-channel | lower 2; upper from a sweep, hard cap from cost |
| classes K | UTD-MHAD (K = 27, r = 3) wins; LW uses a fixed 32 features for any K | cost term only, no evidence that K needs width |
| window length W | none: every run uses 3 s | untested |

Plan: express the rule in physical units (rate in Hz, RF in seconds, channels or sensors), set each knob by a sweep on
datasets spanning its range, take the smallest setting within noise of the best (efficiency first), cap by cost.
First data point: `fusion_scale=0.5,residual=false` on all 16 datasets (seed 0).

### 6.1 Quick tests (seed 0, standard NanoHAR, one knob each)

| dataset | NanoHAR | r = 2 | r = 4 | 2 strides | LW |
|---|---|---|---|---|---|
| UP-Fall (C 42, rule r 9, 20 Hz) | 59.5 | **63.9** (+4.4 [+0.4, +8.3]) | **62.4** (+3.0 [-0.2, +6.2], 8/10 folds) | 59.7 | 60.7 |
| params / MACs vs LW | 0.65 / 0.66x | 0.19 / 0.56x | 0.32 / 0.59x | 0.64 / 0.86x | |
| MHEALTH (C 23, rule r 7) | 93.2 | 92.2 | 93.6 | | 95.0 |
| params vs LW | 0.69x | 0.26x | 0.43x | | |
| UCA-EHAR (C 7, rule r 4, 26 Hz) | 53.5 | 54.1 (+0.7) | | 54.6 (+1.1, 7/10 folds) | 57.3 |

- Narrower fusion on many channels is cheaper and not worse: UP-Fall beats LW with a third or a fifth of its params
  (standing 63.5 -> 81.8, laying 59.0 -> 68.9 at r = 2). The val-train loss gap shrinks (UP-Fall 0.227 -> 0.166,
  MHEALTH 0.149 -> 0.124 at r = 4): less overfitting.
- r = 4 looks like the safer floor: r = 2 costs 1 point on MHEALTH (sitting and relaxing 85.4 -> 77.2).
- 2 strides at low rates: small gain on UCA-EHAR (+1.1), none on UP-Fall. Not worth 0.15-0.2x more MACs.
- UCA-EHAR's loss is not width or resolution: drinking stays at 48-55 vs LW 74.
- MHEALTH caveat: these runs used the SSD copy, where whar-datasets assigns subject ids in file-listing order
  (`os.listdir` unsorted, exFAT), so ids differ from the original runs and the paired bootstrap refuses. Each MHEALTH
  fold holds one subject, so pooled F1 covers the same windows, but the folds' validation splits differ.

### 6.2 Proposed rule (`max_fused=32`) and the 3-seed test

Full reasoning and per-dataset examples: [scaling-rule.md](scaling-rule.md). Section 5 there argues that the
input-adaptive scaling is a contribution of its own (other HAR models keep one fixed configuration).


- Fusion: fused features per view = min(32, 11 sqrt(C)), r = clamp(round(fused / 8), 2, C) -> r = 2, 3, 4. Unchanged
  for C <= 9; caps r at 4 on the 7 datasets with C >= 18 (MotionSense, MHEALTH, HuGaDB, UMAFall, UP-Fall, DSADS,
  PAMAP2). At most 32 fused features per view, like LW's fixed 32. Cost model: params mean 0.68 -> 0.54x LW (0.32-0.37x
  on 38-52 channels), MACs mean 0.56 -> 0.54x.
- Strides: keep, but state in Hz: n_strides = clamp(round(log2(f_s / 6.25 Hz)), 3, 4) (same as now for 3 s windows).
- Test (3 seeds, SSD copy): NanoHAR, A, B with the cap on the 7 many-channel datasets (63 runs); A and B on the 9
  others, where the cap changes nothing (54 runs). Rule variants on few-channel datasets = the uncapped runs.

### 6.3 Capped rule on PAMAP2 (3 seeds) — counterexample

| | LW | NanoHAR (r 10) | cap (r 4) |
|---|---|---|---|
| pooled F1 | 84.1 +- 1.9 | 84.5 +- 1.5 | **81.6 +- 1.9** (-3.0 [-5.7, -0.7], Holm p < 0.001, 7/27 folds better) |
| train / val loss | 0.317 / 0.618 | 0.199 / 0.579 | 0.158 / 0.575 |
| params / MACs vs LW | | 0.71 / 0.54x | 0.32 / 0.49x |

- Per seed with the cap: 82.4, 82.9, 79.4. PAMAP2 turns from a win into a loss against LW.
- The capped model fits the training subjects and their held-out sessions as well (training loss even lower,
  validation loss equal); it loses generalization to new subjects. (Seed 0 alone suggested worse fitting; the 3
  seeds do not support that.)
- Losses on vigorous whole-body classes: descending stairs -8.7, rope jumping -7.2, running -5.6, standing -4.1,
  walking -3.4; lying, cycling, ironing, sitting unchanged. Likely: with 3 IMUs (hand, chest, ankle) and several
  modalities each, 4 virtual sensors per map are too few combinations that transfer across people.
- So the channel count alone does not decide the width: wide fusion overfits on UP-Fall, is neutral on MHEALTH, and
  is needed on PAMAP2. Candidates: a softer cap (`max_fused=48`, r <= 6) or a data-aware rule. The other 6 datasets
  are running.

### 6.4 Capped rule on all 7 many-channel datasets (3 seeds) — mixed, not adopted

| dataset | C | r | LW | NanoHAR | cap (r 4) | vs NanoHAR (95 % CI, Holm p) | val - train gap NH -> cap | params vs LW |
|---|---|---|---|---|---|---|---|---|
| MotionSense | 18 | 6 -> 4 | 91.3 | 92.0 | 92.4 | +0.4 [-0.4, +1.4] | 0.096 -> 0.087 | 0.53 -> 0.39 |
| MHEALTH | 23 | 7 -> 4 | 94.4 | 93.3 | 94.3 | +1.0 (unpaired*) | 0.166 -> 0.148 | 0.69 -> 0.43 |
| HuGaDB | 38 | 8 -> 4 | 46.0 | 43.1 | 43.8 | +0.7 [-0.6, +2.1] | 12.4 -> 9.2 (val loss 12.7 -> 9.5) | 0.62 -> 0.34 |
| UMAFall | 39 | 9 -> 4 | 58.0 | 59.0 | 56.3 | -2.7 [-5.2, +0.1], p 0.14 | 0.352 -> 0.308 (train loss 0.18 -> 0.30) | 0.75 -> 0.37 |
| UP-Fall | 42 | 9 -> 4 | 60.4 | 58.2 | **61.0** | **+2.8 [+0.8, +5.1], p 0.014** | 0.237 -> 0.206 | 0.65 -> 0.32 |
| DSADS | 45 | 9 -> 4 | 91.0 | 90.4 | 88.0 | **-2.4 [-4.4, -0.4], p 0.033** | 0.014 -> 0.017 (val loss up) | 0.75 -> 0.36 |
| PAMAP2 | 52 | 10 -> 4 | 84.1 | 84.5 | 81.6 | **-3.0 [-5.7, -0.7], p < 0.001** | 0.380 -> 0.417 | 0.71 -> 0.32 |

\* MHEALTH: the rerun used another download, whose subject ids differ, so no paired bootstrap.

- Mean over the 7: -0.45 points; over all 16: 73.3 -> 73.1 (LW 72.9); wins 9 -> 8 (UP-Fall becomes a win,
  UMAFall and PAMAP2 become losses). Params mean 0.68 -> 0.54x LW.
- Pattern: the cap helps where wide fusion overfits (UP-Fall, HuGaDB, MHEALTH, MotionSense: gap and validation loss
  fall) and hurts where the width is needed (UMAFall and DSADS fit worse, training loss up; PAMAP2 generalizes worse
  to new subjects). The channel count does not separate the two groups (UP-Fall 42 gains, DSADS 45 loses), nor do
  the number of IMUs or the training-set size at a glance.
- Verdict: r <= 4 is too narrow as a general rule (two significant losses, a lost win); not "nearly free".
  Next candidate: softer cap `max_fused=48` (r <= 6; params 0.45-0.60x LW on these 7 instead of 0.53-0.75x).

### 6.5 Softer cap `max_fused=48` (r <= 6) on the 6 affected datasets (3 seeds) — F1-neutral, params down

MotionSense already has r = 6, so cap 48 changes only these six. Paired subject bootstrap vs NanoHAR, Holm over
the three compared models (cap 48, cap 32, LW).

| dataset | C | r | LW | NanoHAR | cap 32 | cap 48 | cap 48 vs NanoHAR (95 % CI, Holm p) | val - train gap NH / 32 / 48 |
|---|---|---|---|---|---|---|---|---|
| MHEALTH | 23 | 7 -> 6 | 94.4 | 93.3 | 94.3 | **94.5** | +1.3 (unpaired*) | 0.166 / 0.148 / 0.138 |
| HuGaDB | 38 | 8 -> 6 | 46.0 | 43.1 | 43.8 | 42.7 | -0.4 [-1.7, +1.2], p 0.60 | val loss explodes on some folds, not comparable |
| UMAFall | 39 | 9 -> 6 | 58.0 | 59.0 | 56.3 | 57.9 | -1.1 [-2.0, -0.0], p 0.13 | 0.352 / 0.308 / 0.346 |
| UP-Fall | 42 | 9 -> 6 | 60.4 | 58.2 | 61.0 | 60.1 | +1.9 [-0.3, +4.2], p 0.17 | 0.237 / 0.206 / 0.214 |
| DSADS | 45 | 9 -> 6 | 91.0 | 90.4 | 88.0 | 90.3 | -0.0 [-1.9, +1.8], p 1.0 | 0.014 / 0.017 / 0.013 |
| PAMAP2 | 52 | 10 -> 6 | 84.1 | 84.5 | 81.6 | 83.1 | -1.4 [-3.3, +0.6], p 0.35 | 0.380 / 0.417 / 0.414 |

\* MHEALTH: new download, different subject ids (see 6.4). Per seed 95.6 / 93.8 / 94.2 vs NanoHAR 93.2 / 93.8 / 92.7.

- Mean over the 6: +0.03 vs NanoHAR (cap 32: -0.60). Over all 16: 73.31 -> 73.32 (cap 32: 73.11, LW 72.92).
- Wins vs LW 9 -> 8: MHEALTH becomes a win (94.5 vs 94.4), UMAFall (57.9 vs 58.0) and PAMAP2 (83.1 vs 84.1) become
  losses. All three margins are inside seed noise.
- No difference to NanoHAR is significant after Holm. PAMAP2's -1.4 comes from one seed (86.0 / 83.8 / 79.5 vs
  85.0 / 85.8 / 82.8). Cap 48 removes cap 32's significant losses on DSADS and PAMAP2 and keeps about two thirds of
  its UP-Fall gain.
- Cost: params mean 0.68 -> 0.60x LW over 16 (0.45-0.85), MACs 0.56 -> 0.55x.
- HuGaDB stays the clearest loss to LW (-2.9 to -3.8, LW significant at p 0.007) at every width (r 4, 6, 8), so its
  weakness is not the fusion width. The same holds for the remaining gaps on DSADS and UMAFall: they move with
  seeds, not with r.
- Verdict: r <= 6 costs no F1 on average and saves 12 % of params. It is "nearly free" in the sense of the goal,
  but it does not fix the many-channel weakness either. Variants A and B (section 4.8) do not beat it, so C48 is
  the current candidate default.

## 7. Open

- Overfitting losers (UCA-EHAR, Daphnet, MHEALTH, HuGaDB, DSADS): untested. Candidates: `sensor_dropout=0.1`,
  `dropout=0.5`, `n_mix=2`, `view_pool=mixed` (dropout bias may matter there).
- UP-Fall: underfits, but not from resolution. Possibly its 42 mixed channels (lux, EEG, infrared) or 60-step windows.
- HuGaDB: bicycling and sitting in car come from one subject, so both models score 0 (data issue).
- UTD-MHAD: NanoHAR stops at the 150-epoch cap in 62 % of folds.
- Any winner needs HAPT and UniMiB-SHAR as guards, then 3 seeds on all 16 datasets.

## 8. On-device latency (nRF5340 DK, CMSIS-NN), 2026-11-16

Setup: nRF5340 application core (Cortex-M33 with DSP extension, 128 MHz, checked in HFCLKCTRL), nRF Connect SDK
3.0.2, CMSIS-NN from that SDK, `-Ofast`. Firmware `mcu/bench`; the operator lists come from `mcu/gen_ops.py`, which
writes each model as the int8 TFLite operators it exports to (BatchNorm folded, ReLU fused, NHWC with H = time,
W = sensor axes). Each operator runs on random int8 data with weights in RAM, interrupts locked, median of 9
runs. `REDUCE_MAX` and `TRANSPOSE` follow the TFLite Micro reference kernels (no CMSIS-NN kernel exists). No TFLite
Micro interpreter overhead is included. Raw data: `mcu/results/nrf5340_cmsisnn_ops.csv`. MAC counts of the
generated NanoHAR operators equal `cost.py` exactly.

| dataset | NanoHAR (C48) | NanoHAR, axes folded* | King (model_king.py) | NanoHAR MACs | King MACs |
|---|---|---|---|---|---|
| WISDM (3 axes) | 5.0 ms | 4.0 ms | 3.6 ms | 14k | 42k |
| UCI-HAR (9) | 30.7 ms | 23.3 ms | 3.6 ms | 110k | 126k |
| HuGaDB (38) | 157 ms | 122 ms | 11.0 ms | 583k | 756k |
| PAMAP2 (52) | 318 ms | 245 ms | 29.1 ms | 1125k | 1114k |

\* Same weights and math: every depthwise conv runs on the (t, 1, D*c) view of the same memory (weights tiled D
times), stem 1 and its shortcut become depthwise convs with multiplier 4, and pooling uses `MAX_POOL_2D`.

- **MACs do not predict latency on CMSIS-NN.** NanoHAR runs at 34-44 cycles per MAC, King at 1.9-11. At equal MACs
  (PAMAP2) King is 11x faster.
- **A per-kernel model fits the measurements**: cycles = a x output pixels + b x output elements + c x MACs, per
  kernel type. Model totals are reproduced within 0-9 % (in-sample, 12 model/dataset pairs).

  | kernel | cycles per output pixel | per output element | per MAC |
  |---|---|---|---|
  | depthwise, multiplier 1 | 707 | 3 | **21.8** |
  | depthwise, multiplier 4 or 8 | 0 | 98 | 9.1 |
  | depthwise, other multiplier (2, 3, 6) | 828 | 187 | 19.0 |
  | conv k x k | 625 | 122 | 2.2 |
  | conv 1x1 (stride 1 / 2) | 0.5 / 15 | 59 / 51 | 1.9 / 4.0 |
  | fully connected | 238 per row | 6 | 0.05 |
  | add | | 127 | |
  | max pool / reduce max (reference) | | 8 / 113 | |

- **Where NanoHAR's time goes** (UCI-HAR, 30.7 ms): per-axis blocks 64 %, stem shortcuts (1x1 projections and adds)
  29 %, fusion 4 %, pooling 3.5 %. The stems run on T/2 and T/4 with D sensor positions and only 1-8 maps, i.e.
  many output pixels with few channels: the worst case for CMSIS-NN, whose cost is mostly per pixel and per output.
- **Depthwise convs are not cheap here**: about 22 cycles per MAC against about 2 for regular and 1x1 convs. A full
  k5 conv 8 -> 8 (320 MACs per pixel) costs about the same per pixel as our depthwise-separable block (40 + 64 MACs)
  with three times the weights. The MobileNet argument (depthwise saves MACs, so it saves time) does not hold on
  this target.
- **Fusion with r not a multiple of 4 falls to the scalar kernel**: on PAMAP2 r = 6 takes 8.5 ms, r = 8 2.7 ms and
  r = 4 1.4 ms (19 steps, 8 maps). Confirms the CMSIS-NN source.
- **REDUCE_MAX is 12x slower than MAX_POOL_2D** (0.81 vs 0.07 ms for 19 x 48), but pooling is a small share.
- **Adds cost about 127 cycles per element**, so each stem shortcut costs as much as a conv layer.
- Why King is fast: it reaches T/4 and T/8 per axis with fully connected layers on non-overlapping patches (the
  cheapest kernel per output), fuses all axes at T/8, and runs the remaining tail on one time series with 24-48
  channels. Its expensive part is the dense fusion (36 % on PAMAP2), which is still only 2.4 cycles per MAC.
- Caveats: weights in RAM, not flash; random quantization parameters; no interpreter overhead per operator (adds
  roughly the same per operator to both models); one board. LITEWAY-Light is not measured yet. It has the same
  per-axis depthwise structure as NanoHAR, so the paper comparison may still hold, but that is a guess until measured.
- Consequence for the paper: the efficiency claim currently rests on params and MACs. On a CMSIS-NN target these
  do not translate into latency for NanoHAR's structure. Latency must be measured for NanoHAR and LITEWAY-Light
  before any latency claim.

### 8.1 LITEWAY-Light on the same board (2026-11-17)

LITEWAY-Light as released (F = 4, H = 16): LeakyReLU after the stems is its own operator (TFLite Micro reference),
GELU and ELU in the SCTM run as int8 lookup tables, and the (axes, maps) -> (maps, axes) reshape before the SCTM is
a transpose. Its generated MACs match `cost.py` up to the attention's elementwise multiply and sum (< 2 %).

| dataset | LITEWAY-Light | NanoHAR (C48) | NanoHAR / LW | LW folded | NanoHAR folded | King |
|---|---|---|---|---|---|---|
| WISDM | 6.6 ms | 5.0 ms | 0.76 | 5.6 ms | 4.0 ms | 3.6 ms |
| UCI-HAR | 43.0 ms | 30.7 ms | 0.71 | 32.9 ms | 23.3 ms | 3.6 ms |
| HuGaDB | 204 ms | 157 ms | 0.77 | 148 ms | 122 ms | 11.0 ms |
| PAMAP2 | 463 ms | 318 ms | 0.69 | 334 ms | 245 ms | 29.1 ms |

- **NanoHAR is 23-31 % faster than LITEWAY-Light on the device** (0.69-0.77x; with both folded 0.71-0.82x). Its
  MAC ratio on these datasets is 0.51-0.60x, so the latency advantage is smaller than the MAC advantage but real.
  The paper's comparison against LITEWAY-Light holds for latency too.
- LITEWAY-Light has the same bottleneck: per-axis depthwise convs at T/2 and T/4 (64-67 % of its time) and stem
  shortcuts (20-21 %). Its four depthwise blocks at T/4 are the most expensive part (4 x 4.3 ms on UCI-HAR).
- King is 1.8x (WISDM) to 16x (PAMAP2) faster than LITEWAY-Light. Both NanoHAR and LITEWAY-Light leave most of the
  achievable latency on the table on this target.

### 8.2 How the baselines were deployed (literature check, 2026-11-17)

Source: the PDFs in `papers/`. None of the three baselines mentions TFLite Micro or CMSIS-NN.

- **TinyHAR (ISWC '22):** no on-device measurement. Efficiency is params and FLOPs only (trained on an A100). It
  only says the smaller model "facilitates" deployment on a RISC-V Sipeed MAix BiT that is "currently" in use.
- **TinierHAR:** no on-device measurement. Params and MACs only. Keeps a bidirectional GRU (sequential, poorly
  supported by MCU int8 kernels) and argues GRU is faster than LSTM without measuring it.
- **LITEWAY (ISWC '26), §4.3.5 / Table 5:** the only one deployed. STM32L4S5 (Cortex-M4F, 120 MHz), power via ST
  X-NUCLEO-LPM01A, latency averaged over 16 runs via system clock + UART. Toolchain not named; the table columns
  (weights/activations KiB, cycles/MACC, CPU load) match the X-CUBE-AI report format (my inference). Limitations
  state no quantization, pruning or hardware-specific acceleration, and leave "improving cycle/MAC efficiency" to
  future work.

| model (their Table 5) | latency | weights | activations | cycles/MAC | energy/inf |
|---|---|---|---|---|---|
| TinyHAR | 249 ms | 107 KiB | 63 KiB | 13.5 | 19.1 mJ |
| MLP-HAR | 115 ms | 342 KiB | 41 KiB | 12.0 | 8.7 mJ |
| TinierHAR | 81 ms | 40 KiB | 14 KiB | 25.6 | 6.4 mJ |
| LITEWAY-Full | 57 ms | 11 KiB | 16 KiB | 33.9 | 4.4 mJ |
| LITEWAY-Light | 37 ms | 10 KiB | 16 KiB | 30.5 | 2.9 mJ |

- Verdict: all three baselines use params/MACs as the efficiency proxy, and the only measured numbers come from an
  apparently unquantized pipeline at 25-34 cycles/MAC. LITEWAY admits its cycles/MAC are worse than the baselines'
  and wins only on MAC count. Its mixed activations (GELU has no fast CMSIS-NN kernel) were chosen on F1 and MACs,
  not on the target.
- Gap for the paper: a design chosen for CMSIS-NN int8 kernels, reported with measured cycles/MAC, latency and
  arena size, is something none of the baselines provides. King's 2.4 cycles/MAC on the dense fusion (§8) vs. their
  25-34 is the concrete contrast. Caveat: different core and clock (M4F @ 120 MHz vs. our M33), so compare
  cycles/MAC and energy, not raw ms; our own LITEWAY-Light measurement (§8.1) is the like-for-like comparison.

### 8.2 Latency model in the package (`nano_har.latency`), 2026-11-17

Kernel grid: 991 operator configurations (depthwise with multiplier 1 / 4-8 / other, conv k x k, 1x1 at stride 1
and 2, fully connected, pooling, elementwise; channels 1-416, kernels 1-7, several pixel counts), measured on the
board (`mcu/gen_ops.py --set grid`, raw data `mcu/results/nrf5340_cmsisnn_grid.csv`). Per kernel type,
cycles = fixed + a x output pixels + b x output elements + c x MACs, fitted with non-negative least squares on
relative error (`mcu/fit_latency.py`). Coefficients live in `src/nano_har/latency.py`.

Validation on the 448 model operators of 8 / 8.1, which the fit never saw:
- Model totals: NanoHAR -1 to -4 %, NanoHAR folded -1 to -2 %, King -5 to +5 %, LITEWAY-Light -8 to -10 %,
  LITEWAY-Light folded -2 to +5 %. Per operator: median error 0-10 % for every kernel except strided 1x1 convs (19 %)
  and transposes (54 %; the grid has no many-small-transposes case, they are < 1 % of any model).
- Tests (`tests/test_latency.py`) pin: operator MACs equal `cost.py` for 14 config variants, the package operator
  lists equal the measured firmware lists, and the estimates reproduce all 20 measured totals within 12 %.

Estimated latency on all 16 datasets (deployment layout, folded):

- NanoHAR (C48) / LITEWAY-Light: mean 0.72x (0.63-0.79), against a MAC ratio of 0.55x. NanoHAR is faster on all 16.
- What the pending candidates cost in latency (mean over 16, relative to C48):

  | change | MACs | latency |
  |---|---|---|
  | fine block (`fine_blocks=1`) | +13 % | **+23 %** (+20 to +26) |
  | no stem shortcuts (`residual=false`, variant A) | -11 % | **-39 %** (-35 to -45) |
  | r rounded up to a multiple of 4 (3 -> 4, 6 -> 8) | + | -4 to -10 % |
  | `relu_mid` | 0 | 0 (the ReLU stays fused) |

- Consequences: the fine block is much more expensive than its MACs suggest, so its F1 gain (+0.3) would have to
  pay for about a quarter more latency. The stem shortcuts cost almost 40 % of NanoHAR's latency for about +0.6 F1
  (section 4.8); a cheaper way to keep their F1 benefit would be worth a lot. r = 8 instead of 6 on many channels is
  faster despite more MACs (multiplier-4 kernel), and is the old rule's width on HuGaDB.

Next base architecture and ablation plan (from sections 4, 6 and 8): [architecture-next.md](architecture-next.md).

### 4.9 Shortcut alternatives, mini screen (3 seeds): UTD-MHAD, HAPT, USC-HAD

Plan and variants: [architecture-next.md](architecture-next.md), ablation 1. Paired subject bootstrap vs NanoHAR
(the new SSD download pairs with the original runs).

| UTD-MHAD (6 ch, 27 classes) | seeds | mean | vs NanoHAR (95 % CI) | train loss | val - train gap | est. latency vs LW |
|---|---|---|---|---|---|---|
| NanoHAR | 73.3 / 70.6 / 69.5 | 71.2 | | 0.229 | 0.253 | 0.73x |
| no shortcuts (A) | 70.0 / 69.7 / 65.5 | 68.4 | -2.8 [-5.1, -0.2] | 0.258 | 0.309 | 0.45x |
| **no shortcuts, linear stem 1** | 69.6 / 73.8 / 72.0 | **71.8** | **+0.7 [-1.5, +2.4]** | **0.190** | 0.262 | 0.45x |
| stem 2 shortcut only | 69.3 / 73.8 / 66.8 | 70.0 | -1.2 [-2.7, +0.5] | 0.254 | 0.250 | 0.58x |
| LITEWAY-Light | 71.6 / 69.8 / 66.2 | 69.2 | -2.0 [-4.7, +0.9] | 0.322 | 0.156 | 1x |

- The linear stem 1 recovers all of A's loss on the dataset where A lost most (-2.8 -> +0.7) and fits better than
  NanoHAR (training loss 0.190 vs 0.229), at the latency of A. Supports the hypothesis that the shortcuts mattered
  because they passed signed information past the first ReLU.
- Keeping only the stem 2 shortcut is worse (-1.2) despite the shortcut: the stem 1 ReLU is the problem.
- One dataset with a seed spread of about +-2: not a verdict until USC-HAD and HAPT are in.

| HAPT (6 ch, 12 classes) | seeds | mean | vs NanoHAR (95 % CI) | train loss | val - train gap |
|---|---|---|---|---|---|
| NanoHAR | 78.8 / 82.3 / 82.9 | 81.3 | | 0.223 | 0.157 |
| no shortcuts (A) | 82.8 / 81.1 / 77.4 | 80.4 | -0.9 [-2.8, +0.9] | 0.239 | 0.146 |
| **no shortcuts, linear stem 1** | 83.4 / 81.3 / 81.7 | **82.1** | **+0.8 [-0.9, +2.4]** | 0.223 | 0.136 |
| stem 2 shortcut only | 83.4 / 79.6 / 77.2 | 80.1 | -1.2 [-2.8, +0.4] | 0.225 | 0.154 |
| LITEWAY-Light | 75.2 / 80.8 / 79.8 | 78.6 | -2.7 [-5.4, +0.0] | 0.249 | 0.122 |

- Same pattern as UTD-MHAD: linear stem 1 +0.8, stem 2 shortcut only -1.2, A -0.9. Over the two datasets the
  linear stem 1 is +0.75 against NanoHAR and +2.2 against A. Its seed spread is also the smallest of all variants
  here (81.3-83.4).

| USC-HAD (6 ch, 12 classes, 100 Hz) | seeds | mean | vs NanoHAR (95 % CI, Holm p) | train loss |
|---|---|---|---|---|
| NanoHAR | 76.9 / 78.4 / 77.1 | 77.5 | | 0.255 |
| no shortcuts (A) | 76.9 / 75.9 / 75.5 | 76.1 | **-1.4 [-2.4, -0.3], p 0.045** | 0.249 |
| **no shortcuts, linear stem 1** | 79.1 / 77.4 / 74.9 | **77.2** | -0.3 [-1.0, +0.4], p 0.64 | 0.248 |
| stem 2 shortcut only | 76.9 / 76.9 / 77.1 | 77.0 | -0.5 [-1.4, +0.6] | 0.258 |
| LITEWAY-Light | 77.5 / 74.7 / 74.7 | 75.6 | -1.8 [-4.1, +0.1] | 0.267 |

Summary over the three datasets (difference to NanoHAR, points):

| variant | UTD-MHAD | HAPT | USC-HAD | mean | est. latency vs LW (16-dataset mean) |
|---|---|---|---|---|---|
| no shortcuts (A) | -2.8 | -0.9 | -1.4 | -1.68 | 0.44x |
| **no shortcuts, linear stem 1** | +0.7 | +0.8 | -0.3 | **+0.38** | **0.44x** |
| stem 2 shortcut only | -1.2 | -1.2 | -0.5 | -0.98 | 0.57x |
| LITEWAY-Light | -2.0 | -2.7 | -1.8 | -2.20 | 1x |

- **Verdict: the linear stem 1 replaces the stem shortcuts.** On the three datasets where removing them hurt most,
  it is level with NanoHAR (+0.38 on average, no difference significant) where A loses 1.7 (significant on
  USC-HAD), at 0.44x LITEWAY-Light's latency instead of 0.72x. The success criterion of ablation 1 (within 0.3 points
  of NanoHAR) is met.
- Keeping only the stem 2 shortcut is worse than dropping both with a linear stem 1, on all three datasets. The
  information loss at the stem 1 ReLU was the problem, not the missing shortcut.
- LeakyReLU stems, relu_mid and the stem 1 shortcut alone were not run: the linear stem 1 already meets the
  criterion at the lowest latency, so they cannot beat it on cost.
- Not yet covered: many-channel datasets (A lost 1.1 on DSADS and 2.2 on PAMAP2) and the 10 other datasets. Next:
  `residual=false,stem1_linear=true` on all 16 (with `max_fused=48` where it binds).

PAMAP2 (52 ch, 12 classes, 100 Hz; reference C48 = `max_fused=48`, the paper default here):

| PAMAP2 | seeds | mean | vs C48 (95 % CI, Holm p) | params | est. latency |
|---|---|---|---|---|---|
| C48 | | 83.1 | | 4,281 | 242 ms |
| no shortcuts (A) | | 80.9 | -2.2 [-4.3, +0.1], p 0.24 | 4,245 | 136 ms |
| **no shortcuts, linear stem 1** | 84.7 / 84.5 / 82.8 | **84.0** | **+0.9 [-0.7, +2.9], p 0.53** | 4,245 | **136 ms** |
| LITEWAY-Light | | 84.1 | +1.0 [-0.6, +2.5] | 9,492 | 351 ms |

- The linear stem 1 recovers A's loss on the many-channel dataset where A lost most (-2.2 -> +0.9), with the
  smallest seed spread (sd 1.1). Level with LITEWAY-Light (-0.1) at 0.45x its params and 0.39x its latency.
- Run with r = 6 (the r-multiple-of-4 rule is not in the config yet).

| DSADS (45 ch, 19 classes, 25 Hz) | seeds | mean | vs C48 (95 % CI, Holm p) | params | est. latency |
|---|---|---|---|---|---|
| C48 | | 90.3 | | 4,423 | 61 ms |
| no shortcuts (A) | | 89.2 | -1.1 [-2.7, +0.5], p 0.41 | 4,387 | 38 ms |
| **no shortcuts, linear stem 1** | 90.3 / 89.9 / 88.4 | **89.5** | **-0.8 [-1.9, +0.1], p 0.34** | 4,387 | **38 ms** |
| LITEWAY-Light | | 91.0 | +0.6 [-0.7, +2.0] | 8,514 | 77 ms |

- The first dataset where the linear stem 1 does not recover the loss: -0.8 against A's -1.1, and 1.5 below
  LITEWAY-Light (which already beat C48 here). Not significant, but P(diff > 0) is only 0.06.
- DSADS is the only one of the five at 25 Hz (T = 75, so the stems see 3 samples per 0.12 s and the view tensors
  are short). Candidate fixes that cost little: r = 8 (ablation 2, this run used r = 6) or keeping the stem 2
  shortcut on low-rate inputs. Check whether the other 25 Hz / short-window datasets show the same.

Summary over the five datasets (difference to the reference, points): linear stem 1 +0.7 / +0.8 / -0.3 / +0.9 /
-0.8 (UTD-MHAD, HAPT, USC-HAD, PAMAP2, DSADS), mean **+0.26**; A -2.8 / -0.9 / -1.4 / -2.2 / -1.1, mean -1.68.
The linear stem 1 still meets the ablation-1 criterion on average, with one weak dataset (DSADS).

Decision (2026-11-17): the base becomes its own model, **MicroHAR** (`micro-har`): no stem shortcuts, linear stem 1,
r = 2 / 4 / 8 (below 4 channels / below 16 / from 16). NanoHAR stays as it was. Untested parts: r 3 -> 4 on the
6-channel datasets and r 6 -> 8 on the 7 many-channel ones. Run on all 16 datasets: architecture-next.md, section 4.

### 8.3 Fully connected measurements were wrong (found 2026-11-17)

`mcu/bench/src/main.c` passed the FC output dims as `{rows, n_out, 1, 1}`, but `arm_fully_connected_s8` reads the
output count from `output_dims->c`. Every FC call computed one output per row, so FC cycles do not change with
`n_out` (e.g. rows 1000, 64 -> 8 and 64 -> 48 both 447,315 cycles). Fixed in main.c (`{rows, 1, 1, n_out}`), not
re-measured yet.

- Invalid until re-measured: the FC row of the latency model (0.07 cycles/MAC is physically impossible on the M33)
  and every King number in section 8 (King reaches T/4 and T/8 with FC layers on patches, so "FC is the cheapest
  kernel per output" and King's 3.6-29 ms are artifacts of the bug).
- Unaffected: LITEWAY-Light and NanoHAR (FC only in the classifier, < 0.1 % of their time), and all other kernels.
- Paper: `mcu/paper_mcu.py` leaves FC out of the kernel table and King out of the validation until the grid and the
  model operators are re-measured.

### 8.4 MicroHAR measured on the board: latency model validation and layout ablation (2026-11-17)

`uv run python mcu/gen_ops.py --set micro`: MicroHAR's operators exactly as `latency.micro_har_ops` lists them, on all
16 datasets, deployment layout (`microhar`) and direct export (`microhar_unfold`), 464 operators, 9 runs each, no
errors. Raw data: `mcu/results/nrf5340_cmsisnn_micro.csv` (median cycles, 128 MHz). MicroHAR was not used to fit
the latency model, so this is a held-out test. The bench firmware now has the FC fix of 8.3.

| dataset | C | estimated ms | measured ms | error | unfolded ms | fold speedup | measured / LW-Light est. |
|---|---|---|---|---|---|---|---|
| WISDM | 3 | 2.58 | 2.62 | -1.7 % | 3.59 | 1.37x | 0.48 |
| UniMiB-SHAR | 3 | 5.94 | 6.19 | -4.2 % | 8.62 | 1.39x | 0.47 |
| HAPT | 6 | 9.53 | 9.92 | -3.9 % | 15.35 | 1.55x | 0.43 |
| UTD-MHAD | 6 | 9.53 | 9.95 | -4.1 % | 15.38 | 1.55x | 0.43 |
| USC-HAD | 6 | 16.13 | 16.97 | -5.0 % | 26.35 | 1.55x | 0.37 |
| W-HAR | 7 | 45.44 | 47.94 | -5.2 % | 75.41 | 1.57x | 0.37 |
| UCA-EHAR | 7 | 5.79 | 5.99 | -3.4 % | 9.24 | 1.54x | 0.42 |
| UCI-HAR | 9 | 13.40 | 13.94 | -3.9 % | 21.89 | 1.57x | 0.42 |
| Daphnet | 9 | 16.91 | 17.61 | -4.0 % | 27.74 | 1.58x | 0.42 |
| MotionSense | 18 | 26.55 | 27.39 | -3.1 % | 43.88 | 1.60x | 0.43 |
| MHEALTH | 23 | 33.16 | 34.30 | -3.3 % | 54.99 | 1.60x | 0.43 |
| HuGaDB | 38 | 63.70 | 66.03 | -3.5 % | 106.07 | 1.61x | 0.43 |
| UMAFall | 39 | 188.05 | 196.79 | -4.4 % | 322.10 | 1.64x | 0.37 |
| UP-Fall | 42 | 24.10 | 25.11 | -4.0 % | 39.67 | 1.58x | 0.44 |
| DSADS | 45 | 32.28 | 33.60 | -3.9 % | 53.37 | 1.59x | 0.43 |
| PAMAP2 | 52 | 124.78 | 130.79 | -4.6 % | 213.73 | 1.63x | 0.37 |

- **Latency model holds out of sample.** Whole-model error -1.7 to -5.2 %, mean |error| 3.9 %, always an
  underestimate. Median per-operator |error| 3.5 % (deployment layout), 3.1 % over both layouts.
- **Where the error comes from (deployment layout, summed over datasets):** depthwise mult 1 is overestimated by 8 %
  (38 % of the time), depthwise mult 4k is underestimated by 21 % (33 % of the time). Within mult 4k the fusion is
  accurate (+2 %), but Stem 1 as DW x4 on the (T, 1, C) view is predicted 26 % too low. The grid has such shapes
  (150 x 1 x 3/8/12, k5, /2, mult 4/8), but the shared mult-4k coefficients are dominated by the fusion shapes. 1x1 conv -2 %. The two errors
  partly cancel. FC (classifier) is off by 5x because its coefficients come from the buggy FC data of 8.3, but it is
  0.1 % of the time.
- **Memory layout ablation (paper 7.5):** the deployment layout is 1.37-1.64x faster than the direct export (mean
  1.56x), more with more channels. The latency model predicts the unfolded model as well (within 2-6 %).
- **MicroHAR vs LITEWAY-Light:** measured MicroHAR is 0.37-0.48x LW-Light's estimated latency (LW-Light measured on
  4 datasets in 8.1).
- Verdict: the paper can report MicroHAR's latency as measured (not estimated) and quote the held-out error. Do not
  refit the model with these operators while they serve as the held-out test. Open: LITEWAY (full), TinierHAR, and
  the forest are not in the bench yet. Next: a generator for the paper (estimated vs measured, layout ablation).

### 8.5 FC re-measured, LITEWAY-Light and CNN-HAR on all datasets (2026-11-17)

`uv run python mcu/gen_ops.py --set baselines`: the 85 FC operators of the grid (firmware fix of 8.3), LITEWAY-Light
in the deployment layout (`lwlight_fold`) and as released (`lwlight`), and CNN-HAR (`cnnhar`) on all 16 datasets,
each exactly as `nano_har.latency` lists it. 976 operators, no errors. Raw data:
`mcu/results/nrf5340_cmsisnn_baselines.csv`. Firmware changes: buffers 64 -> 96 KB (in, out, weights; RAM 81 %),
MAX_POOL with a stride (CNN-HAR pools 4 steps with stride 2). The latency model counts pooling as output rows and
elements read (unchanged for global pools).

- **FC fixed.** The new FC rows replace the buggy ones in `nrf5340_cmsisnn_grid.csv` (old file kept only in git).
  Refit (`mcu/fit_latency.py --write`) changes only FC: 312 + 279 / row + 78 / output + 2.25 / MAC (was 0.07 / MAC),
  median grid error 2 %. FC is back in the kernel table. King's numbers in section 8 stay invalid (its old FC rows).
- **LITEWAY-Light, 15 datasets** (UMAFall: two operators exceed the buffers). Deployment layout: estimate -6.8 to
  +0.8 %. As released: -14.7 to -10.0 % (the reference operators and the per-axis kernels are underestimated).
- **MicroHAR measured / LITEWAY-Light measured (deployment layout): 0.35 (w-HAR) to 0.45 (WISDM), median 0.41**, on
  15 datasets. Confirms the estimated ratios.
- **CNN-HAR** (`latency.cnn_har_ops`, without LocalResponseNorm, which has no int8 kernel: a lower bound). All
  operators fit on 8 datasets (WISDM, UniMiB-SHAR, HAPT, UTD-MHAD, USC-HAD, UCA-EHAR, UCI-HAR, Daphnet); estimate
  +0.1 to +0.8 %. Measured 29-335 ms, 5.1-7.7x LITEWAY-Light (deployment layout). HARena reports 25.9x as full
  deployments; the gap would be LRN, interpreter, and float fallback, not checked.
- **MicroHAR after the FC refit:** error -5.2 to -1.4 % (the classifier is now estimated correctly).
- Paper: 3.3 validation rewritten on these held-out models (54 model-dataset pairs, max 15 %, median 3.7 %),
  Figure 3 shows CNN-HAR's estimated latency, 6.3 reports the measured ratios. Keys `mcu/val/...`, `mcu/meas/...`.

### 8.6 Full TFLM deployments of MicroHAR and LITEWAY-Light (2026-11-17)

Pipeline: HARena's `MCUBenchmarkTFLITE` (litert-torch 0.9.4, AI Edge Quantizer static int8 per-channel, TFLM at the
pinned commit eb85c46 with CMSIS-NN, -Os, 128 MHz, 10 runs after one warm-up), with our export swapped in by
`mcu/tflm/run.py`: `export_case.py` (our models and dataset shapes, untrained seeded weights), `deploy.py` (MicroHAR
in the deployment layout, BN folded, matches the training module to 6e-7), `fuse_reshapes.py` (litert-torch wraps
each fold/unfold in TRANSPOSE -> RESHAPE -> TRANSPOSE; chains that keep the memory order become one RESHAPE,
bit-identical output; unused opcodes dropped). Results: `mcu/tflm_results/main/experiments/`. Setup notes: needs
`brew install make wget cmake ninja`; the TFLM tree must be generated at the pinned commit with the litert venv on
PATH (old commit calls `python3` with numpy).

- **Reproduction:** HARena's own LITEWAY-Light on HAPT 93.8 ms; our port 93.7 ms (HARena paper: 94 ms).
- **Final MicroHAR graph (UCI-HAR):** QUANTIZE, 10 RESHAPE, 2 PAD, 7 DEPTHWISE_CONV_2D, 4 CONV_2D, 2 MAX_POOL_2D,
  CONCATENATION (+2 QUANTIZE), FULLY_CONNECTED, DEQUANTIZE. All int8, no float fallback, no transposes. The PADs come
  from PyTorch's symmetric padding of the strided convolutions (TFLite SAME pads asymmetrically).
- **Latency, all 16 datasets:** MicroHAR / LITEWAY-Light 0.22 (w-HAR) to 0.30 (UP-Fall), median 0.26 (kernel level:
  0.41). MicroHAR 6.0-486 ms, LITEWAY-Light 23.5-1,966 ms. LITEWAY-Light misses the 1.5 s budget on UMAFall.
- **Full / kernel time:** MicroHAR 2.2-2.6x, LITEWAY-Light 2.7-3.5x (as released: LeakyReLU in float, ELU expanded
  to EXP/SUB/SELECT, transposes). Not yet broken down per operator (needs a profiler in HARena's firmware).
- **Build sensitivity (HAPT, -O3 instead of -Os):** MicroHAR 19.8 ms, LITEWAY-Light 74.4 ms; ratio 0.27 vs 0.25.
- **Deployment layout vs direct export, full deployments:** direct 1.35-1.66x slower (WISDM, HAPT, UCI-HAR, PAMAP2).
- **Arena:** MicroHAR 6.1-132 KB, LITEWAY-Light 10.2-421 KB (0.31-0.60x). UMAFall LW: 421 of ~460 KB available.
- **Flash (firmware):** MicroHAR 135-281 KB, LITEWAY-Light 174-279 KB; MicroHAR smaller on 14/16. Larger on UMAFall
  and PAMAP2: the folded depthwise weights and their per-channel quantization parameters (4-byte scale + 8-byte zero
  point per channel) repeat for every sensor channel (PAMAP2: 4,493 scales, 88 KB model vs 36 KB). Possible fix:
  per-tensor scales for the tiled depthwise layers, or a custom kernel with a channel stride (not tried).
- Paper: 5.4 (pipeline), 6.3 (results), 4.7 (layout, flash cost), 3.4 (LW arena). Keys `mcu/tflm/...` from
  `mcu/paper_mcu.py`. Open: per-operator profile, int8 F1 with trained weights, the other baselines.

### 8.7 Full TFLM deployments of the other neural baselines (2026-11-18)

Same pipeline as 8.6 (`mcu/tflm/run.py --models liteway cnn-har tinierhar`), with HARena's operator lowerings
(global adaptive max pool -> amax, LRN -> slices/adds/POW/DIV). TinierHAR's bidirectional GRU is unrolled by
litert-torch (about 1,400 operators on HAPT). "No fit": error 0x22 (arena allocation) or a flash overflow at link.

| model | fits (of 16) | latency (fits) | over 1.5 s budget |
|---|---|---|---|
| MicroHAR | 16 | 6.0-486 ms | 0 |
| LITEWAY-Light | 16 | 23.5-1,966 ms | 1 (UMAFall) |
| LITEWAY | 16 | 51-4,097 ms | 2 (UMAFall, PAMAP2) |
| TinierHAR | 12 (no fit: USC-HAD, PAMAP2 RAM; w-HAR, UMAFall flash) | 91-973 ms | 0 |
| CNN-HAR | 8 (no fit on every dataset with >= 18 channels and w-HAR) | 488-5,312 ms | 6 |

- CNN-HAR's arena reaches 410 KB on USC-HAD (6 channels, 300 steps); its first layers keep 50 maps at almost full
  temporal resolution for every channel. HARena: fits 17/29.
- Figure 3 now shows measured TFLM latency for every neural model (log axes, "no fit" marks), not estimates. The
  estimates remain in the CSV and in the kernel-level text of 6.3. Abstract and intro use the measured ratio.
- Keys `mcu/tflm/{lwfull,cnn,tinier}/...` in `mcu/paper_mcu.py`.

### 8.8 What sets peak RAM in the full deployments (2026-11-18)

`mcu/tflm/peak_tensors.py` (litert env) reads each deployed int8 `model.tflite`, plans tensor lifetimes as TFLM does
(producer to last consumer, weights excluded), and finds the operator with the largest live set
(`mcu/tflm_results/main/peak_tensors.csv`). Paper: 3.5, 4.7, 6.3, Table `tab:deployment` (all deployments per dataset).

| model | peak at | live tensors at the peak | share of arena | rest of arena |
|---|---|---|---|---|
| LITEWAY-Light | LEAKY_RELU after stem 2 (every dataset) | its input and output in **float32** (quantizer leaves LeakyReLU in float: DEQUANTIZE -> LEAKY_RELU -> QUANTIZE) + int8 stem 1 output kept for the stem 2 shortcut. PAMAP2: 2 x 124.8 KB + 31.2 KB | 31-98 %, median 82 % | 7.0-10.1 KB |
| MicroHAR | first QUANTIZE (every dataset) | float32 input window + its int8 copy (HARena feeds float). PAMAP2 62.4 + 15.6 KB | 14-86 % | 5.2-22.1 KB, ~0.3 KB per channel |
| MicroHAR, int8 only | PAD before a strided depthwise conv | the activation + its padded copy (litert emits explicit PAD for PyTorch's symmetric padding at stride 2). UCI-HAR 5,760 B vs 4,104 B analytic (paper 4.7 corrected) | | |
| TinierHAR | (varies) | small | 9-23 % | 63-189 KB for 647-1,972 operators (~0.1 KB per operator: interpreter structures of the unrolled GRU) |

- MicroHAR's int8 activation peak is 0.22-0.25x LITEWAY-Light's on all 16 datasets: no shortcut operand, no float activation.
- MicroHAR's arena overhead grows ~0.3 KB per sensor channel, consistent with the per-channel requantization
  parameters of the tiled depthwise filters (same cause as the flash cost on UMAFall/PAMAP2).
- Possible free RAM saving, not done: give the strided convolutions TFLite-SAME padding (1 before, 2 after) so that
  litert emits no PAD (PAMAP2 int8 peak 63.2 -> ~46.8 KB). Needs retraining, so only if the model changes anyway.
- Feeding int8 windows from the sensor driver would remove the float input from MicroHAR's peak (78.0 -> 63.2 KB on PAMAP2).

### 9.1 MicroHAR vs LITEWAY-Light on all 16 datasets, 3 seeds (2026-11-18)

`micro-har` (r = 2/4/8, linear stem 1, no shortcuts) finished on all 16 datasets. Pooled macro-F1, mean over seeds,
paired subject bootstrap, Holm over 16 datasets (`scripts/paper_results.py`):

| dataset | C | LW-Light | MicroHAR | Δ | 95 % CI | Holm p |
|---|---|---|---|---|---|---|
| WISDM | 3 | 77.8 | 78.4 | +0.7 | [−0.8, +2.0] | 1.000 |
| UniMiB-SHAR | 3 | 53.0 | 53.9 | +0.9 | [−0.2, +2.0] | 1.000 |
| HAPT | 6 | 78.6 | 81.9 | +3.3 | [+0.9, +5.5] | 0.059 |
| UTD-MHAD | 6 | 69.2 | 71.5 | +2.4 | [−0.5, +5.1] | 1.000 |
| USC-HAD | 6 | 75.6 | 76.3 | +0.7 | [−1.3, +3.3] | 1.000 |
| w-HAR | 7 | 69.3 | 72.6 | +3.3 | [−0.5, +6.2] | 0.892 |
| UCA-EHAR | 7 | 56.8 | 52.3 | −4.6 | [−6.4, −2.6] | 0.003 |
| UCI-HAR | 9 | 95.9 | 94.7 | −1.2 | [−1.8, −0.5] | 0.003 |
| Daphnet | 9 | 65.6 | 63.4 | −2.2 | [−4.8, −0.1] | 0.466 |
| MotionSense | 18 | 91.3 | 92.0 | +0.7 | [−0.4, +1.6] | 1.000 |
| MHEALTH | 23 | 94.0 | 94.7 | +0.7 | [−0.7, +2.0] | 1.000 |
| HuGaDB | 38 | 46.0 | 43.8 | −2.2 | [−3.9, −0.8] | 0.060 |
| UMAFall | 39 | 58.0 | 57.9 | −0.1 | [−2.0, +2.5] | 1.000 |
| UP-Fall | 42 | 60.4 | 59.6 | −0.9 | [−3.6, +2.0] | 1.000 |
| DSADS | 45 | 91.0 | 89.7 | −1.3 | [−3.9, +1.1] | 1.000 |
| PAMAP2 | 52 | 84.1 | 81.1 | −3.0 | [−5.9, 0.0] | 0.548 |
| mean | | 72.9 | 72.7 | −0.2 | 8 wins, 8 losses | |

- **Verdict: parity, not a win.** No significant difference on 14/16, significant losses on UCA-EHAR and UCI-HAR,
  no significant win. The goal "beat LW-Light slightly" is not met on macro-F1; the paper now claims "as accurate
  as LITEWAY-Light" at 0.22–0.30x its measured TFLM latency (8.6).
- **Channels:** C < 9: 6/7 wins, +0.9 on average (only loss UCA-EHAR, T = 78, the shortest window).
  C ≥ 9: 2/9 wins, −1.1. The four clear losses with r = 8 (HuGaDB, UP-Fall, DSADS, PAMAP2) point at the fusion
  width on many channels (cap 32 / r = 4 already lost ~2.5 points on DSADS and PAMAP2, 6.2–6.4). Paper 7.2 tests it.
- **Seed stability:** mean seed SD 1.0 (MicroHAR) vs 1.4 (LW-Light), smaller on 10/16 (HAPT 0.7 vs 3.0).
- **UTD-MHAD r:** r = 4 gives 71.5 (+2.4 over LW), r = 3 gave 71.8; r = 2 still untested.
- **MHEALTH (resolved 2026-11-18):** the dataset was downloaded again before the MicroHAR runs and its subject ids
  changed. `liteway-light` was rerun on mhealth (3 seeds: 95.0 / 94.6 / 92.3, pooled 94.0 instead of 94.4), the
  pairing is exact now. MHEALTH Δ +0.3 -> +0.7 [−0.7, +2.0]; mean, wins, significance unchanged; mean seed SD
  LW 1.5 vs MH 1.0, MH smaller on 11/16; C >= 9 group −1.0. Old runs in `runs_old/`.

### 9.2 Results presentation (2026-11-18)

Figure 3 now shows macro-F1, measured latency, and measured peak RAM (TFLM arena) per dataset, with dashed lines at
the 1.5 s budget and the 449 KB arena of HARena's firmware. Params and MACs moved to a per-model summary table
(`tables/summary.tex`, Sec. 6): medians over datasets, deployment medians over the datasets where a model fits.
MicroHAR is best in every cost column (median 1.9k params, 164k MACs, 53 ms, 19 KB RAM, 156 KB flash, 16/16 fit and
in time); LITEWAY-Light has the higher mean F1 (72.9 vs 72.7). Table 8 (`tables/deployment.tex`) bolds the lowest
latency, RAM, and flash per dataset.

- **Update (same day): geometric means relative to LITEWAY-Light.** The summary table now reports costs as the
  geometric mean over datasets, absolute for LITEWAY-Light and relative to it for every other model on the datasets
  where that model fits (medians over different dataset subsets were not comparable: CNN-HAR fits only the 8 small
  ones). MicroHAR: 0.67x params, 0.49x MACs, 0.26x latency, 0.43x peak RAM, 0.87x flash. LITEWAY 2.09x latency,
  0.74x RAM; TinierHAR 2.38x / 4.06x (12 datasets); CNN-HAR 26x / 8.2x (8 datasets; HARena reports 25.9x latency).
  Macro-F1 stays the arithmetic mean (planned summary; the median would favour MicroHAR, 74.4 vs 72.5, and switching
  after seeing results would be cherry-picking).
- **Pareto figure** (`figures/pareto.pdf`, Sec. 6.4): macro-F1 difference vs latency and vs peak RAM relative to
  LITEWAY-Light, one point per model and dataset, diamonds = geometric-mean cost ratio and mean ΔF1, dotted front.
  With two trained models both are on both fronts. Becomes informative once LITEWAY, TinierHAR, CNN-HAR, and the
  random forest are trained under our protocol.
- **Update: reference switched to MicroHAR** (summary table and Pareto figure). Costs of every other model as
  multiples of MicroHAR's on the same datasets (geometric mean): LITEWAY-Light 1.49x params, 2.03x MACs, 3.86x
  latency, 2.33x peak RAM, 1.16x flash; LITEWAY 8.08x latency, 1.71x RAM; TinierHAR 8.86x / 8.82x (12 datasets);
  CNN-HAR 105x / 17x (8 datasets). MicroHAR absolute: 2.1k params, 151k MACs, 52.9 ms, 21.4 KB RAM, 169 KB flash.
  The text keeps "MicroHAR 0.26x LITEWAY-Light" (gm/mh/* = inverse of gm/lw/*, exact on the same datasets).

### 9.3 Fine block on MicroHAR (`micro-har+fine_blocks=1`), interim (2026-11-18, runs still going)

Screen: PAMAP2, Daphnet, HuGaDB, DSADS (expected gains), w-HAR, MotionSense (guards), 3 seeds, SSD copies (subjects
pair exactly with the `micro-har` runs). Adopt if mean over the six >= +0.5 vs `micro-har`, no significant loss,
w-HAR within about -2. Pooled macro-F1 per seed on the subjects finished so far:

| dataset | seeds done | MicroHAR | + fine block | Δ (paired bootstrap on complete seeds) | LW-Light |
|---|---|---|---|---|---|
| PAMAP2 | 3/3 | 81.1 | 82.8 | **+1.7 [+0.0, +3.6], p 0.048** (+2.6 / +1.5 / +0.9) | 84.1 |
| HuGaDB | 2/3 (+7/10 folds) | 44.0 | 43.7 | −0.4 [−2.8, +2.4] (+0.8 / −1.5; partial −0.3) | 45.7 |
| DSADS | 2/3 (+3/8 folds) | 89.5 | 89.9 | +0.4 [−1.7, +2.5] (−0.4 / +1.2; partial +4.1 on 3 subjects) | 91.0 |
| Daphnet | 1/3 | 61.5 | 63.2 | +1.7 (seed 0 only) | 63.9 |
| w-HAR | 0/3 | | | not started | |
| MotionSense | 0/3 | | | not started | |

- Trend: positive on the many-channel losses, but smaller than the old B-vs-A estimate (PAMAP2 +1.7 instead of +3.5,
  HuGaDB −0.4 instead of +1.1). Interim mean over the four with data: about +0.9 (Daphnet one seed).
- Even with the gain, PAMAP2 (82.8 vs 84.1) and HuGaDB stay below LITEWAY-Light.
- Not decidable yet: the guards (w-HAR lost 4.8 with the old fine block) are still to run.
- Stopped by the user after this interim (in favour of the head screen, 9.4); the guards never ran.

### 9.4 Where MicroHAR wins and loses against LITEWAY-Light (2026-11-18)

Script: scratchpad `gap.py` (per dataset: traits, training/validation loss at the best epoch, val-test F1 gap,
per-class pooled F1 over 3 seeds). Δ = MicroHAR − LITEWAY-Light pooled macro-F1.

**Dataset traits (Spearman ρ with Δ over 16 datasets):** channels C ρ −0.56 (p 0.02), windows per class ρ −0.51
(p 0.04), training-set size ρ −0.46 (p 0.07); sampling rate, window length, classes, subjects, strides, class
imbalance all |ρ| < 0.3. Losses: C ≥ 9 (2 of 9 wins) or many windows per class (UCA-EHAR 1,015, UCI-HAR 1,043).
Wins: few channels and few windows per class (UTD-MHAD 22, MHEALTH 255, UniMiB 324, w-HAR 417, HAPT 578).

**Fit:** training loss MicroHAR − LITEWAY-Light correlates with Δ (ρ −0.55, p 0.03). Where MicroHAR loses, it fits
the training subjects slightly worse (UCI-HAR 0.070 vs 0.054, UP-Fall 0.125 vs 0.111, UCA-EHAR 0.472 vs 0.454):
underfitting, not overfitting. Where it wins, it fits better (UTD-MHAD 0.174 vs 0.322, w-HAR 0.058 vs 0.104).
Exception PAMAP2: MicroHAR fits far better (0.193 vs 0.389) and still loses, i.e. it overfits the 9 subjects.

**Activity types (per-class F1 difference, pooled, classes grouped by name):**

| type | classes | mean Δ per class | C < 9 | C ≥ 9 |
|---|---|---|---|---|
| transitions (sit-to-stand, ...) | 21 | **+4.5** (81 % positive) | +5.6 | −0.3 |
| static postures (sitting, standing, lying, elevator) | 43 | **−1.1** (63 % negative) | −0.4 | **−1.6** |
| falls | 14 | −1.3 | −1.3 | −1.2 |
| locomotion | 71 | −0.3 | +0.2 | −0.7 |

Largest static losses: HuGaDB elevator −10, PAMAP2 standing −10, UP-Fall standing −8, UCA-EHAR standing −7, DSADS
lying on back −6. On C ≥ 9, MicroHAR confuses static classes with each other more often than LITEWAY-Light
(UCI-HAR 7.2 vs 6.6 %, HuGaDB 46.6 vs 43.8, UP-Fall 11.3 vs 7.2, DSADS 13.8 vs 11.5, PAMAP2 14.4 vs 12.5).

**Hypothesis: MicroHAR is additive across sensor channels.** The encoder runs per channel, fusion is linear, and
the classifier is linear. For a static window (constant over time) the max over time is the value itself, so the
logits are a sum of per-channel terms, Σ_c g_c(x_c), without interactions between channels. Telling postures apart
from several body-worn sensors needs such interactions (thigh orientation given an upright chest). LITEWAY-Light
mixes all channels early (1×1 projection) and processes the mix nonlinearly. Transitions need temporal detail,
which MicroHAR's max over a fine short view captures, hence its gains there. Fits: losses grow with C and sit in
static classes; underfitting on many-channel data.

**Candidate (targeted like r): `head_hidden=16`**, a hidden layer of 16 units with ReLU in the classifier. Adds
cross-channel interactions after pooling at the cost of one small FC layer: params PAMAP2 5,493 -> 6,101 (LW 9.5k),
UCI-HAR 1,062 -> 1,814. An old `nonlinear_fusion` (ReLU right after fusion, code removed) lost 8 points on
UniMiB-SHAR (seed 0, C = 3), so the nonlinearity goes after pooling and the rule would apply only to C ≥ 9.
Screen: UCI-HAR, HuGaDB, UP-Fall, DSADS, PAMAP2 (losses) + MotionSense (guard, C ≥ 9 win), 3 seeds, SSD.
Adopt for C ≥ 9 if the mean over the six is >= +0.5 vs `micro-har`, no significant loss, and the static
confusions drop (mechanism check). Separate case: UCA-EHAR (C = 7, 26 Hz, T = 78) loses transitions and drinking,
likely the 3 Hz rate after three strides (two strides gave +1.1 on seed 0 earlier), not addressed here.
- **Channels or body positions?** Body positions with a sensor (approximate, from the dataset descriptions, to be
  verified): single position n = 8, mean Δ +0.35, 6 wins; several positions n = 8, mean Δ −0.69, 2 wins.
  ρ(Δ, positions) −0.41 (p 0.11) vs ρ(Δ, C) −0.56 (p 0.02). The mechanism is about positions (interactions between
  body parts), C is the proxy available from the input shape; they disagree on UCI-HAR (9 ch, 1 position),
  MotionSense (18 ch, 1), w-HAR (7 ch, 2).
- **Control needed for a channel-dependent rule:** the head screen tests only C >= 9. Few-channel control: WISDM,
  HAPT, USC-HAD, UCA-EHAR (12 runs). If the head helps there too, use it everywhere (no channel rule); if it is
  neutral there, the relative cost (+70 % params on UCI-HAR-sized models, +11 % on PAMAP2) argues for C >= 9 only.

### 9.5 Head screen, interim (seed 0, partial; 2026-11-18)

| dataset | folds | MicroHAR | head_hidden=16 | Δ | static confusions MH / head / LW | train loss MH / head |
|---|---|---|---|---|---|---|
| PAMAP2 | 9/9 | 81.8 | 82.7 | +0.9 | 13.2 / **10.6** / 9.1 % | 0.199 / 0.165 |
| HuGaDB | 8/10 | 43.6 | 40.4 | −3.2 | 48.8 / 57.7 / 49.7 % | 0.280 / **0.624** (val loss 0.93 -> 7.4) |
| DSADS | 6/8 | 88.9 | 86.0 | −2.9 | 14.1 / 19.2 / 10.5 % | 0.004 / 0.007 |

- PAMAP2 behaves as the hypothesis predicts (better fit, fewer static confusions, +0.9).
- HuGaDB and DSADS train *worse* with the head: it makes optimization harder instead of adding capacity. The plain
  16-unit hidden layer is a bottleneck (DSADS has 19 classes, more than the hidden units) and replaces the linear
  classifier, so it starts worse than MicroHAR.
- Next candidate: `head_residual=true`, logits = W x + V relu(U x) with V initialized to zero, so training starts
  from MicroHAR's linear classifier and the branch only adds interactions. Params with 16 units: PAMAP2 5,493 ->
  7,765, HuGaDB 4,364 -> 6,620, DSADS 5,715 -> 8,083 (LW 9,492 / 7,107 / 8,514), UCI-HAR 1,062 -> 2,198 (LW 2,037).
  Latency and RAM barely change (two small FC layers), but MicroHAR's parameter advantage shrinks on C >= 9.

### 9.6 Residual head, interim (`head_hidden=16,head_residual=true`; 2026-11-18, runs still going)

| dataset | seed | folds | MicroHAR | residual head | Δ | static confusions MH / head / LW | train loss MH / head / LW |
|---|---|---|---|---|---|---|---|
| PAMAP2 | 0 | 9/9 | 81.8 | 81.0 | −0.7 (CI −3.7 to +1.8) | 13.2 / 11.9 / 9.1 % | 0.199 / **0.090** / 0.468 |
| PAMAP2 | 1 | 8/9 | 81.7 | 81.7 | +0.1 | 12.5 / 12.8 / 15.3 % | 0.147 / 0.132 / 0.349 |
| HuGaDB | 0 | 10/10 | 43.8 | 42.7 | −1.1 (CI −4.7 to +1.2) | 46.6 / 50.2 / 45.6 % | 0.350 / 0.413 / 0.323 |
| HuGaDB | 1 | 5/10 | 44.4 | 46.5 | +2.1 | 55.5 / 52.2 / 52.7 % | 0.279 / 0.292 / 0.327 |
| DSADS | 0 | 7/8 | 89.7 | 90.0 | +0.3 | 13.4 / 12.9 / 9.4 % | 0.004 / 0.003 / 0.006 |

- The residual head fixes the plain head's damage (no more −3 drops), but gives no gain: −0.7, +0.1, −1.1, +2.1
  (half a seed), +0.3. Every difference is inside seed noise.
- On PAMAP2 the training loss halves (0.199 -> 0.090) without any test gain. The extra capacity is used to fit the
  training subjects, not to generalize to the held-out one. MicroHAR already fits training data better than LW
  everywhere (LW 0.468 on PAMAP2), so the gap to LW is not underfitting and not missing channel interactions.
- Static-posture confusions move by about 1 point either way, with no consistent direction.
- LW itself varies strongly across seeds on PAMAP2 (85.7 vs 80.8): part of the PAMAP2 "loss" in Table 7 is seed noise.
- Verdict (pending the remaining folds): reject the head. It costs about +2.3k params on C >= 9 for no measurable gain.

### 9.7 The many-channel gap survives every post-encoder change (2026-11-18)

Pooled macro-F1, mean over 3 seeds, by model version (scratchpad `versions.py`):

| dataset | C | LW | NanoHAR (r sqrt, residual) | NanoHAR cap 48 | MicroHAR |
|---|---|---|---|---|---|
| UCI-HAR | 9 | 95.9 | 94.3 | | 94.7 |
| Daphnet | 9 | 65.6 | 62.7 | | 63.4 |
| HuGaDB | 38 | 46.0 | 43.1 | 42.7 | 43.8 |
| UP-Fall | 42 | 60.4 | 58.2 | 60.1 | 59.6 |
| DSADS | 45 | 91.0 | 90.4 | 90.3 | 89.7 |
| UMAFall | 39 | 58.0 | 59.0 | 57.9 | 57.9 |
| PAMAP2 | 52 | 84.1 | 84.5 | 83.1 | 81.1 |

- UCI-HAR, Daphnet, HuGaDB, UP-Fall and DSADS lose to LW in every version. Fusion width (r 4 to 10, 6.4/6.5),
  shortcuts, stem 1 activation and a classifier head (9.5/9.6) do not close it. Only PAMAP2 and UMAFall move, and
  they move with seeds.
- Everything after the encoder has been varied, so the remaining suspect is the encoder itself: it runs the same
  8 filters on every channel separately, whatever the modality (acc, gyro, mag, EMG, lux, HR), and channels meet
  only after the encoder. LW mixes all channels with a 1x1 projection before any temporal filter.
- Candidate (untested): learned linear input projection C -> 16 for C > 16, before stem 1. It is cheaper than MicroHAR
  on many channels (cost model: MACs HuGaDB 543k -> 339k, UP-Fall 207k -> 120k, DSADS 279k -> 155k, PAMAP2 1001k ->
  559k; params down 1-1.5k), so it is worth having even if F1 is only neutral. It does not touch UCI-HAR or Daphnet
  (C = 9).
- Implemented as `input_proj=16` (bias-free `nn.Linear(C, 16)` on the sensor axis before stem 1, off when C <= 16;
  r then follows the 16 projected channels, i.e. 8). Measured params: MotionSense 2,310 -> 2,470, MHEALTH 3,533 ->
  3,453, HuGaDB 4,364 -> 3,564, UMAFall 4,919 -> 4,071, UP-Fall 4,491 -> 3,499, DSADS 5,715 -> 4,579, PAMAP2
  5,493 -> 4,021. MotionSense (C 18) gets slightly more expensive. Not yet in the TFLM export or the latency model.
- Screen: `micro-har+input_proj=16` on PAMAP2, HuGaDB, DSADS, UP-Fall (losses) + MotionSense, MHEALTH (guards),
  3 seeds. Adopt for C > 16 if the mean over the six is >= 0 vs `micro-har` (it is cheaper, so parity is enough)
  and no dataset loses significantly; a gain of >= +0.5 would also narrow the gap to LW.

### 9.8 Input projection, interim (`input_proj=16`; 2026-11-18, runs going) — clearly worse

| dataset | seed | folds | MicroHAR | input_proj=16 | Δ | train / val loss MH / proj / LW |
|---|---|---|---|---|---|---|
| PAMAP2 | 0 | 9/9 | 81.8 | 75.5 | **−6.2 [−11.4, −1.7], p 0.001** | 0.199 / **0.459** / 0.468 train |
| PAMAP2 | 1 | 3/9 | 94.0 | 83.1 | −10.9 | 0.147 / 0.221 / 0.349 train |
| HuGaDB | 0 | 9/10 | 43.6 | 40.0 | −3.6 | val 2.6 / 13.0 / 7.6 |
| DSADS | 0 | 5/8 | 89.1 | 84.4 | −4.6 | 0.004 / 0.009 / 0.006 train |

- Every finished comparison loses 3.6 to 10.9 points. On PAMAP2 and DSADS the training loss rises (PAMAP2 to LW's
  level): mixing the raw channels down to 16 before any filter discards information the per-channel encoder used.
- Conclusion with 9.5/9.6: neither adding interactions after pooling nor mixing channels before the encoder helps.
  Processing each channel on its own is a strength of MicroHAR, not the cause of the many-channel gap. Reject.
