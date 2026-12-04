# NanoHAR architecture findings (running log)

Living record of what we tested after the 16-dataset comparison, why, and what it showed. Meant as the source for the
paper's ablation and discussion sections. Add every finished experiment here, with numbers, and mark what is still
single-seed. Starting point and cross-dataset analysis: [weakness-analysis.md](weakness-analysis.md).

Conventions: pooled macro-F1 (%); "seed 0" = one seed, 10 folds; "3 seeds" = 30 folds. Differences with a 95 % interval
come from `micro-har-eval` (paired subject bootstrap). One-seed differences under about 1 point are within noise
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

### 8.2 Latency model in the package (`micro_har.latency`), 2026-11-17

Kernel grid: 991 operator configurations (depthwise with multiplier 1 / 4-8 / other, conv k x k, 1x1 at stride 1
and 2, fully connected, pooling, elementwise; channels 1-416, kernels 1-7, several pixel counts), measured on the
board (`mcu/gen_ops.py --set grid`, raw data `mcu/results/nrf5340_cmsisnn_grid.csv`). Per kernel type,
cycles = fixed + a x output pixels + b x output elements + c x MACs, fitted with non-negative least squares on
relative error (`mcu/fit_latency.py`). Coefficients live in `src/micro_har/latency.py`.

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
each exactly as `micro_har.latency` lists it. 976 operators, no errors. Raw data:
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

### 9.9 MicroHAR vs King (v16, `model_king.py`): structure and cost (2026-11-18)

No F1 for v16 exists in this repo or on disk (its docstring refers to `nano-har-v15+dropout=0.45` runs elsewhere).
Registered as `king` in `registry.py` (no options) so it can be trained here. Cost: params measured from the
module, MACs from layer hooks, latency from the fitted per-kernel model (`latency.py` COEFFS, FC fixed in 8.3;
estimates, not TFLM measurements; the old King numbers in 8 remain invalid).

| dataset | C | params King / MH / LW | MACs (k) King / MH / LW | est. ms King / MH / LW |
|---|---|---|---|---|
| WISDM | 3 | 2,995 / 630 / 1,029 | 42 / 13 / 27 | 3.4 / 2.6 / 5.5 |
| HAPT | 6 | 4,297 / 1,356 / 1,731 | 189 / 64 / 132 | 13.7 / 9.6 / 23.3 |
| UCA-EHAR | 7 | 4,585 / 1,388 / 1,899 | 115 / 40 / 81 | 8.3 / 5.8 / 14.2 |
| UCI-HAR | 9 | 5,531 / 1,062 / 2,037 | 126 / 96 / 196 | 8.5 / 13.4 / 33.4 |
| MHEALTH | 23 | 14,738 / 3,533 / 4,620 | 340 / 274 / 497 | 18.9 / 33.2 / 80.3 |
| HuGaDB | 38 | 26,513 / 4,364 / 7,107 | 756 / 543 / 971 | 37.7 / 63.7 / 155.1 |
| UP-Fall | 42 | 28,624 / 4,491 / 7,746 | 266 / 207 / 358 | 13.7 / 24.1 / 57.3 |
| DSADS | 45 | 31,512 / 5,715 / 8,514 | 363 / 279 / 486 | 18.2 / 32.3 / 77.5 |
| PAMAP2 | 52 | 34,674 / 5,493 / 9,492 | 1,114 / 1,001 / 2,213 | 70.8 / 124.8 / 351.1 |

- Structure: both encode each axis with shared weights and then fuse. King then keeps a wide fused trunk (32-48
  maps) and processes it *after* fusion (residual k5 conv, attention pool, three pooled views). MicroHAR fuses to
  8 x r features and only max-pools. So King has nonlinear temporal processing after fusion, which neither the
  post-pool head (9.5/9.6) nor the pre-encoder projection (9.8) tested.
- Many axes (C >= 9): King's patch FC stem is about 1.7x faster than MicroHAR (estimated) at 1.1-1.4x the MACs,
  but costs 5-6x MicroHAR's params (3-4x LW). Few axes: King's full k7 conv stem is 1.3-1.4x slower than MicroHAR.
- Screen (dry-run checked): `king` on UCI-HAR, PAMAP2, HuGaDB, DSADS, UP-Fall, Daphnet (MH losses) and HAPT,
  UCA-EHAR, WISDM (few-channel), 3 seeds.

### 9.10 King, interim (seed 0, partial; 2026-11-18)

| dataset | folds | MicroHAR | King | Δ vs MH | LW | static confusions MH / King / LW | train loss MH / King / LW |
|---|---|---|---|---|---|---|---|
| PAMAP2 | 6/9 | 80.4 | 84.4 | +4.0 | 87.5 | 13.1 / **6.9** / 7.1 % | 0.199 / 0.237 / 0.468 |
| HuGaDB | 6/10 | 44.7 | 45.1 | +0.4 | 46.4 | 58.3 / 58.6 / 58.0 % | 0.350 / 0.437 / 0.323 |
| DSADS | 5/8 | 89.1 | 86.4 | −2.7 | 89.6 | 12.7 / 10.9 / 9.9 % | 0.004 / 0.005 / 0.006 |

- King stays below LW on all three so far (−3.1, −1.3, −3.2 on the same folds), so the "clearly beats LW" bar is
  not met yet.
- PAMAP2 is the one real signal: static-posture confusions halve to LW's level (13.1 -> 6.9 %) and F1 gains +4.0 over
  MH. The first mechanism check that moved: processing after fusion, before pooling, does help postures there. It
  does not carry over to HuGaDB or DSADS.
- **Seed 0 complete:** PAMAP2 MH 81.8 / King 83.3 / LW 85.7 (King vs MH +1.6 [−3.3, +6.1]; confusions 13.2 / 6.7 /
  9.1 %); HuGaDB 43.8 / 44.5 / 45.5 (+0.7 [−1.7, +3.9]); DSADS 89.6 / 87.7 / 91.3 (**−1.9 [−3.7, −0.5], p 0.001**).
  King trails LW on all three by 1.0 to 3.6 points with 5-6x MicroHAR's params. Seed 1 partial points the same way
  (PAMAP2 +2.7 on 4 folds, HuGaDB +0.1, DSADS −3.1 on 2). PAMAP2's posture confusions stay halved (below LW).

### 9.11 What LW-Light and CNN-HAR have that MicroHAR lacks (2026-11-18)

Correction to 9.4/9.7: LW-Light does not mix channels before its encoder. Like MicroHAR (and CNN-HAR), it runs
shared (k x 1) convs per axis first. The differences are all at or after fusion:

| | LW-Light | CNN-HAR | MicroHAR | tested where |
|---|---|---|---|---|
| time resolution at fusion | T/4 (no stride after the stems) | about T/4 (two pool /2) | T/8, T/16 at 100 Hz | `n_strides=2`: UCI-HAR, HAPT, UP-Fall, UniMiB (4.1-4.3); static postures gained on UCI-HAR, never on multi-position data |
| fusion wiring | dense: all 8 maps x D axes -> 16 | dense 1 x D conv: 20 maps x D -> 400 | per map: r mixes of the D axes | UCI-HAR, older model, seed 0 (3): no gain |
| nonlinearity after fusion, before pooling | temporal dw conv + GELU, ELU branch | ReLU + LRN | none (linear fusion -> max) | after pooling only (head, 9.5/9.6): no gain; King's post-fusion trunk (9.10): PAMAP2 postures only |
| temporal pooling | softmax attention (weighted mean) | max | max | UCI-HAR, older model, seed 0 (2): mean views hurt |
| width at fusion | 16 x 2 | 400 | 8 r per view (64) | r sweep (6.4/6.5): gap moves with seeds, not r |

- The two untested candidates on the losing datasets are resolution at fusion and mean (attention) pooling. Both were
  only tested on UCI-HAR (one body position, older model, seed 0).
- Pooling fits the pattern best: MicroHAR loses on many-channel datasets by generalizing worse to new subjects, not by
  fitting worse (PAMAP2, and the head lowered training loss without a test gain). On a static window, max over time
  picks the noise peak of each channel, which differs between people, and the classifier sums such peaks over 38-52
  channels. A mean estimates the orientation (gravity) level. LW averages, and King's attention view also averages
  and halved PAMAP2's posture confusions. CNN-HAR uses max, so its F1 on these datasets would separate pooling from
  the other differences (no CNN-HAR runs yet).
- Cheapest test: `micro-har+view_pool=mixed` (short view max, long view mean). Same parameters (PAMAP2 5,493), the
  long view's MAX_POOL_2D becomes AVERAGE_POOL_2D on the board. Resolution (`n_strides=2`) costs latency, since the
  per-axis blocks run at twice the length.
- **Correction (pooling was already tested on PAMAP2).** Older single-view model (`multi_scale=false,n_mix=1`),
  seed 0, PAMAP2: base 84.1, `mean_pool` (max + mean) **80.3**, attention pool (LW's, wider model) 84.1, `map_mixing`
  83.6, LW 85.7. HAPT: 80.1 / 80.9 / 79.9 / 81.7, LW 75.2. Mean pooling hurt PAMAP2 by 3.8 points and attention
  pooling did not help, so pooling is ruled out as the fix, also on many channels. Dense wiring (`map_mixing`)
  neither. Of 9.11's table only resolution at fusion (T/4) is untested on multi-position data, and it costs latency.

### 9.12 Fusion at T/4: two ways, estimated latency (2026-11-18, not implemented)

(a) `n_strides=2`: everything stays per channel at T/4 (as tested on UCI-HAR, HAPT, UP-Fall, UniMiB in 4.1-4.3).
(b) Fuse right after stem 2 (T/4) into r virtual sensors, then run the remaining strided and mixing blocks on the
r virtual sensors instead of the C channels (LW and King also fuse first and process the fused signal after).
Latency model estimates (ms; MH / a / b / LW): WISDM 2.6 / 3.3 / 2.3 / 5.5, HAPT 9.6 / 12.2 / 8.2 / 23.3,
UCI-HAR 13.4 / 16.9 / 9.9 / 33.4, MHEALTH 33.2 / 42.1 / 22.7 / 80.3, HuGaDB 63.7 / 78.8 / 38.3 / 155.1, UP-Fall
24.1 / 29.0 / 14.0 / 57.3, DSADS 32.3 / 39.1 / 18.6 / 77.5, PAMAP2 124.8 / 176.1 / 78.9 / 351.1.
- (a) costs 1.2-1.5x MicroHAR's latency. (b) is *cheaper* than MicroHAR everywhere (0.85-0.58x), most on many
  channels, because only the two stems run per channel.
- Risk of (b): the channels are fused after a receptive field of only 13 input steps (two k5 stride-2 stems), close
  to the raw-input fusion that failed in 9.8, while LW fuses after four more per-axis k5 blocks at T/4. Prior
  evidence on T/4: (a) helped UCI-HAR postures and HAPT, hurt UniMiB (receptive field); `early_short` (pooling a
  linearly fused T/4 view) did not help UCI-HAR.
- **King, 3 seeds complete** (pooled F1, mean of seeds; paired subject bootstrap):

  | dataset | MicroHAR | King | LW | King − MH | King − LW | static confusions MH / King / LW* |
  |---|---|---|---|---|---|---|
  | PAMAP2 | 81.1 | 81.9 | 84.1 | +0.8 [−2.9, +4.2] | −2.2 [−6.1, +1.3] | 14.4 / **7.6** / 12.5 % |
  | HuGaDB | 43.8 | 44.5 | 46.0 | +0.7 [−0.4, +2.4] | **−1.5 [−2.9, −0.1], p 0.03** | 27.9 / 27.0 / 24.2 % |
  | DSADS | 89.7 | 88.3 | 91.0 | −1.4 [−5.3, +2.0] | **−2.6 [−4.9, −1.1], p < 0.001** | 6.6 / **2.6** / 4.7 % |

  \* static classes without elevator-moving and car (other set than the interim rows above).
  King is not better than MicroHAR on any of the three and loses to LW on all three (significantly on HuGaDB and
  DSADS), at 5-6x MicroHAR's params. It halves the static-posture confusions on PAMAP2 and DSADS, but the F1 does
  not follow, so the postures are not what holds MicroHAR back there either. Verdict: nothing to borrow.

## 10. Extension datasets (WEAR, HARMES, Opportunity, SAD, HHAR, REALDISP, HAR70+)

`EXTRA_DATASETS` in `benchmark.py`: HARena datasets with at most ~50k windows at 3 s not used so far (GOTOV and
Hang-Time left out), plus WEAR and HARMES. Script: scratchpad `extra.py` (complete seeds, paired subject bootstrap).
Running three terminals in parallel ran the laptop out of RAM (16 GB, datasets are loaded in memory) and disk
(HARMES fold caches 7.5 GB, REALDISP data 12-15 GB): run one dataset at a time.

### 10.1 Interim (2026-11-18)

| dataset | C | seeds | MicroHAR | LW-Light | Δ (95 % CI) | per class |
|---|---|---|---|---|---|---|
| Opportunity | 133 | 3 | 80.2 (82.6 / 77.2 / 80.8) | 86.2 (79.2 / 87.1 / 92.5) | **−6.0 [−11.1, −0.5], p 0.011** | lie −19, stand −4 |
| WEAR | 12 | 2 | 86.9 | 85.8 | +1.1 [−0.6, +2.6] | lunges +6, push-ups +4; stretching −2 to −3 |

- Opportunity follows the many-channel pattern (most channels so far, losses on the static postures, lie −19), but it
  has only 4 subjects and LW swings 79 to 93 across seeds.
- WEAR (12 channels, 4 limb positions, sports exercises) is a MicroHAR win so far.

### 10.2 Six of seven complete (2026-11-19; REALDISP and HARMES seed 2 running)

| dataset | C | positions | MicroHAR | LW-Light | Δ (95 % CI) | per class (MH − LW) |
|---|---|---|---|---|---|---|
| WEAR | 12 | 4 limbs | 86.9 | 85.4 | **+1.5 [+0.2, +2.7], p 0.020** | lunges +6, push-ups +5; stretching −3 |
| SAD | 60 | 5 | 98.8 | 98.6 | +0.1 [−0.9, +1.5] | ceiling |
| HHAR | 6 | 1 (phones, watches) | 81.8 | 82.2 | −0.4 [−1.9, +1.2] | stand −3 |
| HAR70+ | 6 | 2 (back, thigh) | 65.3 | 67.3 | −2.0 [−6.1, +3.5] | **stairs down −16** (35 windows), lying −4; stairs up +2, shuffling +3 (names corrected in 10.4) |
| Opportunity | 133 | many | 80.2 | 86.2 | **−6.0 [−11.1, −0.5], p 0.011** | **lie −19**, stand −4 |
| HARMES | 12 | 2 wrists | 57.9 | 63.6 | **−5.7 [−6.2, −5.2], p < 0.001** (3 seeds, updated 2026-11-19) | **making tea −26**, cleaning table −13, floor cleaning −12; cream hands +9 |

- Out of sample, the channel rule from 9.4 does not hold: HARMES (12), HAR70+ (6) and HHAR (6) lose, SAD (60) ties.
- What the losses share is the kind of class: static postures defined by orientation (Opportunity lie, HAR70+ lying,
  HHAR stand, as before PAMAP2/DSADS/UP-Fall standing and lying) and slow, low-amplitude hand activities (HARMES
  household tasks, as before UCA-EHAR drinking). The wins are vigorous, peaked movements (WEAR exercises, HAPT and
  UTD-MHAD transitions and gestures). MicroHAR's max over time favors peaks; classes described by a sustained level
  or a slow pattern suffer.
- Caveat: mean pooling did not help PAMAP2 (9.11), so "max pooling" alone is not the fix; the observation is about
  which activities MicroHAR handles, not yet about why.
- HARMES is the largest loss so far and has only wrist sensors, so it is a clean case to study (2 channels groups,
  15 ADL classes, 20 subjects).

### 10.3 Pooling screen setup (2026-11-19)

- New `view_pool="attention"`: short view max, long view weighted by a softmax over time (one score per step from a
  1x1 conv over the fused features, LITEWAY's attention pooling). It can learn anything between max (sharp weights)
  and mean (flat weights). Cost: +8r params (+32 to +64), +0.4 to +0.7 ms estimated (score, SOFTMAX, MUL, AVGPOOL).
  Not yet in the TFLM export.
- Screen: `micro-har+view_pool=mixed` and `micro-har+view_pool=attention` on HAR70+ ("sitting −16", actually stairs down, see 10.4), Opportunity
  (lie −19), HARMES (making tea −26) and WEAR (guard: MicroHAR wins on peaky exercises), 3 seeds, one terminal after
  REALDISP. Works if the static and slow classes gain on the first three and WEAR holds.
- Earlier attention evidence (older single-view model, seed 0): PAMAP2 84.1 vs 84.1, HAPT 79.9 vs 80.1.
- **CMSIS-NN coverage of the attention view** (TFLM tree in HARena's MCUBenchmarkTFLITE build): score 1x1 conv ->
  `arm_convolve_1x1_s8` (optimized); SOFTMAX -> `arm_softmax_s8` (optimized, needs time on the last axis, RESHAPE is
  free); weighted sum over time as AVERAGE_POOL_2D x t -> `arm_avgpool_s8` (optimized; a plain `.sum()` exports as
  SUM, which only has the reference kernel, as in LW's export). **Not optimized: the MUL** of the (t, g) features with
  the (t, 1) weights. It broadcasts, and TFLM's CMSIS-NN MUL then falls back to `BroadcastMul4DSlow` (reference). The
  latency model prices it as `arm_elementwise_mul_s8`, so the +0.4-0.7 ms estimate is low (about 1.2k elements at
  t = 19, g = 64). Fixes if attention wins: BATCH_MATMUL (1 x t) x (t x g) replaces MUL + pool (TFLM has a CMSIS-NN
  batch_matmul kernel), or tile the weights to g channels so the MUL has equal shapes.
- **BATCH_MATMUL route checked in the TFLM source:** `kernels/cmsis_nn/batch_matmul.cc` runs int8 through
  `arm_batch_matmul_s8` (CMSIS-NN, fully-connected machinery, input and filter zero points supported, unlike int16).
  The kernel wants the right-hand matrix transposed: (1 x t) weights times the (t x g) features needs the features as
  (g x t), which TFLM produces at run time with the reference transpose (about 1.2k elements, small). So the whole
  view is CONV 1x1 -> RESHAPE -> SOFTMAX -> BATCH_MATMUL (+ transpose), all but the transpose on CMSIS-NN kernels.
  Not yet exported or measured: litert must emit BATCH_MATMUL for `torch.matmul(w, h)`, and the bench firmware needs
  a BATCH_MATMUL case.

### 10.4 Pooling screen, first results (2026-11-19)

Macro-F1, pooled over subjects, Δ vs MicroHAR with the paired subject bootstrap.

| dataset | seeds | MicroHAR | mixed | attention | LW-Light |
|---|---|---|---|---|---|
| HAR70+ | 3 | 65.3 | 63.1 (Δ −2.1, CI [−5.2, +1.9], p 0.35) | 63.0 (Δ −2.3, CI [−5.0, +1.5], p 0.24) | 67.3 |
| HARMES | seed 0 | 58.5 | 62.2 (Δ +3.6, CI [+2.5, +4.8]) | 61.9 on 7/10 folds (Δ +4.0 on the same 14 subjects) | 64.2 |
| WEAR | — | | failed, see below | failed | |

- **HAR70+ class names were wrong in 10.2 and in my scripts.** whar-datasets numbers HAR70+ labels by first
  appearance in the CSVs (`pd.factorize(..., sort=False)` in `cfg_har70.py`), but its name list and `activity_df` are
  sorted by raw code. True order of label ids 0-6: standing, shuffling, walking, sitting, lying, stairs down, stairs
  up (raw codes 6, 3, 1, 7, 8, 5, 4). Training and macro-F1 are unaffected, only per-class names. Supports: walking
  13168, sitting 6340, standing 3814, lying 2677, shuffling 219, stairs down 34, stairs up 35 windows. HARMES names
  checked against its `activity_df`: correct.
- **Audit of all 23 datasets (2026-11-19): only HAR70+ is affected.** whar-datasets realigns parser ids to the config
  name order by name (`_align_activity_ids_to_config`), so names go wrong only when a parser's own activity table
  disagrees with its session ids. That happens only in `cfg_har70.py` (sessions numbered by first appearance, table
  by sorted raw code). All other parsers build both from the same rows (`drop_duplicates` after `factorize`, or the
  same `factorize` order for UniMiB, UMA-Fall, FallDet) or from one fixed map (WEAR, HARMES, HHAR, UCA-EHAR,
  USC-HAD, HuGaDB, UTD-MHAD, UP-Fall, REALDISP). Selected subsets (W-HAR, Daphnet, MHEALTH, PAMAP2, Opportunity,
  REALDISP drop one "unknown/other" class) keep the available order, and the unused output is the last one (zero
  test windows in every result), so `selected + ["(empty)"]` is right. Supports per name are plausible everywhere
  (HAPT transitions 16-107, Opportunity lie smallest at 502, UP-Fall falls about 230, lying recall 95-100 %).
  So all per-class findings before 10.2 (paper datasets) stand; only the HAR70+ line in 10.2 was wrong.
- HAR70+ per-class F1 (MicroHAR / mixed / attention / LW): stairs down 25.8 / 26.5 / 22.6 / 41.9, stairs up
  39.9 / 29.8 / 30.6 / 37.9, lying 85.5 / 85.2 / 85.9 / 89.1, sitting 93.9 / 92.6 / 93.6 / 94.7, shuffling
  19.2 / 16.4 / 17.0 / 15.9, walking and standing 93-99 for all.
- So the HAR70+ macro-F1 is decided by the two stair classes with 34-35 windows each (a few subjects): one class is
  1/7 of macro-F1, and 10 F1 points there is about 1.4 macro points from a handful of windows. That is why seeds swing
  by 9 points. Neither pooling helps: attention and mixed lose on stairs up (−10), which is periodic and peaky, where
  max over time is the right summary. The real static gap (lying 85.5 vs 89.1, MicroHAR confuses sitting with lying
  in 11.7 % of sitting windows, LW 3.7 %) is not fixed by pooling either (mixed lowers sitting -> lying to 5.3 %
  but makes lying worse).
- HARMES: both poolings close about two thirds of the 6-point gap to LW on seed 0. This is the first change that
  moves HARMES. Seeds 1 and 2 are pending.
- WEAR: all 6 runs failed within seconds. The SSD copy of WEAR has only 8 of 24 subject files (an interrupted
  earlier download), and whar-datasets' parse hash says "up to date", so it does not redownload; windowing then fails
  with "Subject count does not match the dataset configuration". The MicroHAR and LW WEAR runs are fine (24 subjects,
  downloaded fresh to the internal disk). Fix: delete `wear/` on the SSD and rerun WEAR.
- Verdict so far: pooling is dataset-dependent (helps HARMES, no gain on HAR70+, where the difference is noise from stairs). Wait for HARMES seeds 1-2, Opportunity
  and WEAR before deciding.

## 11. Paper dataset swap (2026-11-19)

- Decision (author): WEAR, SAD and HHAR replace UCA-EHAR, HuGaDB and Daphnet in the paper set. The paper now says
  "16 datasets of the dataset suite in HARena", without per-dataset selection reasons. The old three stay in
  `EXTRA_DATASETS`, so their runs and MCU measurements remain usable.
- Effect on the recognition results: mean macro-F1 MicroHAR 79.5 vs LW-Light 79.0 (was 72.7 vs 72.9), 10 wins and
  6 losses (was 8/8), significant after Holm only UCI-HAR (loss). Largest gain HAPT +3.3, largest loss PAMAP2 −3.0.
  With LW-Light and MicroHAR only, MicroHAR alone is on both Pareto fronts.
- Done 2026-11-19 (11.1, 11.2). Was pending: MCU measurements for the WEAR, SAD and HHAR shapes. The kernel
  benchmark (`gen_ops.py --set micro baselines --datasets wear sad hhar`, 253 operators, firmware builds, RAM 81 %)
  and the full TFLM deployments of all five models. Until then `mcu/paper_mcu.py` fails, and variables-mcu.tex,
  tables/deployment.tex and the geometric means over measured cost (13 datasets) are from the old set.

## 12. Would LW-Light's denser fusion help MicroHAR? (2026-11-19, analysis only)

Board shares (nRF5340, kernel bench), PAMAP2:

| | fusion share of MACs | fusion share of time | cycles per MAC |
|---|---|---|---|
| LW-Light (transpose + SCTM dw k5 + two dense 416 -> 16) | 52 % | 10 % | 5.3 overall; dense 1x1 1.9, SCTM dw 24 |
| MicroHAR (1 x D depthwise, mult 8, both views) | 13 % | 4 % | 5.4 |

- The dense projections are only 3 % of LW-Light's time (1.9 M of 61 M cycles). Most of its fusion time is the SCTM
  depthwise and the transpose. MACs overstate dense fusion, so latency is not what argues against it.
- Expressiveness: LW-Light's linear fusion is dense but narrow (all 8 maps x D axes -> 16). MicroHAR's is wider (8 r
  per view) but each output sees one map. Neither contains the other. `map_mixing` gives every output access to all
  maps (factorized) and was tested: UCI-HAR 94.6 -> 94.7, PAMAP2 84.1 -> 83.6 (older model, seed 0, section 3, 9.11).
  King's dense 400-wide fusion: no gain over MicroHAR on PAMAP2, HuGaDB, DSADS (3 seeds, 9.12).
- MicroHAR's losses on many channels are generalization, not fit (PAMAP2 train loss 0.199 vs LW 0.468), so more
  capacity at fusion is unlikely to close them.
- Cost of fully dense fusion at MicroHAR's width (8 D -> 8 r): PAMAP2 fusion params 3.3k -> 26.6k (total about 29k,
  3x LW-Light), latency about +10 ms (+8 %). `map_mixing` adds only c^2 r = 512 params.

## 13. Dropout placement in MicroHAR (2026-11-19, analysis only)

- Current: `nn.Dropout(0.3)`, elementwise on the encoder output (maps x time x axes), right before fusion, with
  independent masks for the short and long views. Fusion -> BatchNorm -> max follow. MicroHAR's defaults do not touch it.
- Earlier unlogged runs (older single-view model, seed 0): `dropout=0,sensor_dropout=0.1` vs base (dropout 0.3):
  HAPT 80.1 -> 80.4, PAMAP2 84.1 -> 84.0. No effect (and confounded: both settings change).
- Never tested: `dropout=0.5` on the overfitting datasets, dropout shared over time (whole series of one map on one
  axis), and recalibrating the BatchNorm statistics with dropout off (dropout before BN shifts the variance that BN
  learns during training away from the test-time variance; can be checked on frozen checkpoints without training).

### 13.1 Candidate: MicroHAR+ = `map_mixing=true,dropout_site=pooled,dropout=0.15` (cost only, not trained)

- Params +128 (r = 2), +256 (r = 4), +512 (r = 8). Stays below LW-Light everywhere except UTD-MHAD (already above:
  2,331 -> 2,587 vs 2,226). MACs +2 % (PAMAP2) to +16 % (WISDM).
- Latency (rough: +2 cycles per mixing MAC, +14.5 cycles per transposed element, LW-Light's measured transpose):
  +0.0 to +0.7 ms (PAMAP2 124.8 -> 125.4). The latency model does not support `map_mixing`, and TFLM has no
  per-slot matmul: export needs either r split 1x1 convs or folding into a dense 1 x D conv (c^2 r D weights, 26.6k on
  PAMAP2), so the real overhead is unmeasured.
- Pooled dropout is free at inference and removes both dropout mismatches (BatchNorm variance, max peak bias).
- Prior evidence for map mixing (older single-view model, seed 0): HAPT 80.1 -> 81.7, PAMAP2 84.1 -> 83.6, UCI-HAR
  94.6 -> 94.7.

### 13.2 BatchNorm recalibration on frozen MicroHAR checkpoints (3 seeds, 8 datasets; `scripts/bn_recalibrate.py`)

BatchNorm statistics recomputed on the training windows with dropout off (cumulative average), then re-evaluated.
No weights change. Base reproduces the saved pooled F1 exactly. Δ F1 vs base, mean of 3 seeds (per seed):

| dataset | C | fusion BNs only | all BNs |
|---|---|---|---|
| UniMiB-SHAR | 3 | +0.5 (+0.5, +0.3, +0.8) | +0.8 |
| HAPT | 6 | +0.7 (+1.3, −0.2, +0.9) | +0.7 |
| UTD-MHAD | 6 | +0.6 (+0.3, +0.5, +0.9) | 0.0 |
| USC-HAD | 6 | 0.0 | 0.0 |
| MHEALTH | 23 | 0.0 | −0.1 |
| UMAFall | 39 | −0.6 (−0.7, −0.4, −0.7) | −0.5 |
| DSADS | 45 | −0.1 | −0.1 |
| PAMAP2 | 52 | −0.1 (0.0, −0.7, +0.4) | 0.0 |
| mean | | +0.1 | +0.1 |

- Small gains on 3 of 4 few-channel datasets, a consistent loss on UMAFall, nothing on PAMAP2 or DSADS. The
  dropout-induced variance shift is real but does not limit MicroHAR where it loses. Not adopted.
- The max peak bias (2.1) is the other dropout mismatch and is not addressed by this. Pooled dropout (13.1) removes
  both by construction.

### 11.1 Kernel bench for the new paper shapes (2026-11-19, nRF5340)

`gen_ops.py --set micro baselines --datasets wear sad hhar`, 253 operators, 9 runs each, appended to
`mcu/results/nrf5340_cmsisnn_micro.csv` (84 rows) and `nrf5340_cmsisnn_baselines.csv` (169 rows). Sums of operator
medians (ms): MicroHAR HHAR 10.3, WEAR 18.7, SAD 88.7; LW-Light 30.2 / 57.5 / 276.1; CNN-HAR 172.1 / 337.7 / 114.8.
- Consistency check against HAPT (same 150 x 6 input): LW-Light and CNN-HAR operators identical (ratio 1.000), MicroHAR
  operators 3-4 % slower than in the 2026-11-17 MicroHAR bench (e.g. stem1 297.6k vs 286.8k cycles). Clock unchanged
  (baselines match), so likely code or memory layout of this firmware build. Slightly against MicroHAR on the three
  new datasets in the kernel-level numbers only; the full TFLM deployments are measured separately.

### 11.2 Full TFLM deployments for WEAR, SAD, HHAR (2026-11-19, `mcu/tflm/run.py --out main`)

| model | HHAR ms | WEAR ms | SAD ms |
|---|---|---|---|
| MicroHAR | 23.5 | 43.3 | 219 |
| LW-Light | 93.7 | 167 | 752 |
| LITEWAY | 198 | 348 | 1,537 (late) |
| TinierHAR | 273 | 374 | 1,173 |
| CNN-HAR | 2,523 | 4,464 (late) | does not fit (arena needs 1.9 MB) |

- MicroHAR's flash is larger than LW-Light's on SAD (235 vs 230 KB), as on UMAFall and PAMAP2.
- Paper regenerated (variables-mcu.tex, deployment table, geometric means now over 16 datasets, Pareto). Held-out
  latency-model error for MicroHAR now −7.5 to −1.4 % (was −5.2), from the 3-4 % slower MicroHAR kernels of 11.1.
  `paper_mcu.py` memory() now ignores peak-tensor rows of datasets outside the paper set; lists use serial commas.

### 11.3 Random forest on the MCU (2026-11-19, pipeline only)

- HARena: the forest is excluded from its TFLM pipeline (the median needs a sort, which TFLM lacks). Its ExecuTorch
  pipeline runs it with a custom C++ tree kernel, but fitted on synthetic windows, which HARena itself says distorts
  size and cost.
- Ours: plain C in a Zephyr app (`mcu/forest`, -Os like HARena's MinSizeRel). Per window, the ten minimal features
  per channel (median by selection), then all 100 trees (depth <= 8), argmax of the averaged leaf probabilities.
  Forest as const data in flash (int16 feature, float32 threshold, int16 right child or leaf row; left child = next
  node; float32 leaf probabilities), window float32 in RAM. `gen_forest.py` writes the header from a run checkpoint.
- `RandomForestHAR` now saves its trees in the checkpoint (`get_extra_state`), so new `random-forest` runs carry the
  forest. Runs finished before (UMAFall, PAMAP2 seed 0, SAD seed 0 folds 0-8) have none.
- Board check, synthetic forest (150 x 6, 6 classes, 2,428 nodes): 76.5k cycles = 0.60 ms, predicted class matches
  Python, features within 2 ppm, model data 50 KB, firmware 83 KB flash, 18 KB RAM (Zephyr included).

### 11.4 TinyHAR and MLP-HAR as baselines (2026-11-19)

- Code: HARena's ports (identical files) as `baselines/tiny_har.py` and `baselines/mlp_har.py`, HARena's defaults,
  registry names `tinyhar` and `mlp-har`. Analytic cost models `cost.tiny_har` and `cost.mlp_har` match the modules
  exactly (params; MACs against torch's FLOP counter; MLP-HAR's FFT counted as the deployed DFT, 2 S^2 per segment).
- Size: TinyHAR 83k-800k params, MLP-HAR 37k-5.0M (w-HAR), against LW-Light's 1-11k.
- TFLM (int8, HARena pipeline, FFT lowered to DFT matmuls), 16 datasets:
  - TinyHAR fits on 12 (not w-HAR, UMAFall, PAMAP2, SAD), 190 ms (WISDM) to 2,475 ms (MHEALTH), all within the
    3 s window. Flash 303-935 KB.
  - MLP-HAR fits on 10 (not w-HAR, UMAFall, UP-Fall, DSADS, PAMAP2, SAD; USC-HAD just fits at 1,039 KB flash), 48 ms
    (WISDM) to 1,621 ms (MHEALTH), all within the window.
  - MicroHAR on the same datasets: 6-87 ms, so TinyHAR is 28-38x and MLP-HAR 8-19x slower.
- Training: not run yet (96 runs, 3 seeds x 16 datasets x 2 models).
- Fix on the way: `train.py` saved checkpoints with `v.cpu()` for every state entry, which would have crashed every
  new random-forest run (its trees are a dict, 11.3). Non-tensors are now saved as they are.
- Paper (2026-11-19): both added to Sec. 2 (MLP-HAR), 5.3, 6.1 (figure, MCU paragraph), the summary table, the
  Pareto figure and the appendix deployment table (now 7 models, \scriptsize). Geometric means relative to MicroHAR
  where they fit: TinyHAR latency 33x, RAM 10x, flash 3.34x, params 111x; MLP-HAR latency 14x, RAM 3.66x, flash
  3.04x, params 264x. Budget 1.5 s: TinyHAR misses it on 4 of 12, MLP-HAR on 1 of 10 (MHEALTH). F1 pending.

## 14. Per-class F1 by activity type, MicroHAR vs LITEWAY-Light (2026-11-20, paper Fig. 6)

Script: `scripts/paper_activity.py` (3 seeds, pooled per-class F1, MicroHAR minus LITEWAY-Light). Classes grouped by
name into static postures, periodic activities, and transitions and brief events; gestures (UTD-MHAD), household
tasks, elevator rides, stretching holds and null classes left out (41). 14 datasets: w-HAR and MotionSense skipped,
because their class ids follow first appearance in the raw data and their cache is not on the SSD.

| group | classes | mean | median | MicroHAR better |
|---|---|---|---|---|
| static postures | 29 | -1.2 | -0.6 | 9 |
| periodic activities | 81 | +0.2 | +0.0 | 41 |
| transitions and brief events | 31 | +2.4 | +1.2 | 21 |

Verdict: same pattern as the earlier version (Sec. 1: transitions +2.8, static -1.1), now for MicroHAR on 14
datasets. Supports the two-view claim at equal mean macro-F1. Open: the per-group view ablation (short only / long
only), and w-HAR / MotionSense once their cache is available.

### 11.5 First baseline results in the paper (2026-11-20, local runs, 3 seeds each)

- Pooled macro-F1 (3 seeds), MicroHAR in brackets: TinyHAR WISDM 83.9 (78.4), UniMiB 57.4 (53.9); MLP-HAR WISDM 74.7,
  UniMiB 38.1, HAPT 81.6 (81.9), UTD-MHAD 72.1 (71.5), HHAR 77.9 (81.8).
- Pareto fronts (latency and RAM) now TinyHAR and MicroHAR, but TinyHAR's point rests on 2 datasets only. Paper
  sentence reworded to name the front without "only"; check comment says it is interim.

### 11.6 Random forest on the MCU, measured (2026-11-23, nRF5340 app core, 128 MHz)

- Forests from `random-forest` seed 1, fold 0 (seed 0 has no saved trees for PAMAP2, SAD, UMAFall), one firmware per
  dataset via `sh mcu/forest/run_all.sh`; results in `mcu/results/nrf5340_forest.csv`. Latency = DWT cycles of
  feature extraction + all 100 trees, interrupts locked, window already in RAM; 9 runs after 2 warm-up, min = median
  on every dataset (deterministic). Every predicted class matches Python; features within 18 ppm.
- RAM = the forest's working buffers (float32 window, one channel copy, features, votes), the analogue of the TFLM
  arena; firmware columns are the whole Zephyr image (linker totals).

| dataset | ms | nodes | model KB | RAM KB | firmware flash KB | firmware RAM KB |
|---|---:|---:|---:|---:|---:|---:|
| DSADS | 2.03 | 8,794 | 399.0 | 15.3 | 442.8 | 28.8 |
| HAPT | 0.76 | 14,706 | 462.1 | 4.4 | 494.8 | 17.8 |
| HHAR | 0.75 | 24,680 | 483.4 | 4.4 | 516.0 | 17.8 |
| MHEALTH | 2.09 | 4,800 | 152.6 | 15.0 | 195.8 | 28.5 |
| MotionSense | 1.74 | 10,806 | 212.4 | 11.9 | 252.6 | 25.3 |
| PAMAP2 | 8.78 | 16,036 | 503.7 | 64.2 | 595.5 | 77.6 |
| SAD | 5.11 | 5,516 | 120.1 | 38.1 | 186.5 | 51.6 |
| UCI-HAR | 0.93 | 14,368 | 282.0 | 6.2 | 316.5 | 19.7 |
| UMAFall | 13.08 | 12,546 | 468.7 | 95.3 | 590.6 | 108.8 |
| UniMiB | 0.56 | 23,050 | 949.0 | 2.5 | 979.7 | 16.0 |
| UP-Fall | 1.65 | 15,330 | 451.5 | 11.8 | 491.9 | 25.2 |
| USC-HAD | 1.24 | 17,234 | 541.1 | 8.5 | 577.3 | 21.9 |
| UTD-MHAD | 0.86 | 4,056 | 251.1 | 4.4 | 283.7 | 17.9 |
| w-HAR | 2.92 | 6,466 | 153.3 | 23.7 | 203.0 | 37.2 |
| WISDM | 0.37 | 17,762 | 348.3 | 1.1 | 378.0 | 14.5 |
| WEAR | does not fit | 29,016 | 1,250.5 | | flash overflows by 263 KB | |

- Verdict: the forest is fast (0.37-13 ms, below MicroHAR's 6-87 ms TFLM latency) because the latency is the
  feature pass (scales with window size T x C: UMAFall, PAMAP2, SAD slowest), not the trees (UniMiB, 23k nodes,
  0.56 ms). Its cost is flash: 120-949 KB of tree data, UniMiB uses 96 % of the 1 MB flash and WEAR does not fit.
  RAM is the float32 window (1-95 KB), larger than an int8 input would need.
- Script fix: a 15 s serial capture ended before a 500 KB image finished flashing, and J-Link handed the result to
  the next capture; `run_all.sh` now captures 45 s and checks each line's dataset.
- Paper (2026-11-23): forest in Fig. results, the summary table, the Pareto figure and 6.3 (`mcu/rf/...` keys from
  `paper_mcu.py`; `paper_results.py` reads `nrf5340_forest.csv` for `random-forest`). 5.4 now says the forest runs
  as plain C in float32 and what its RAM counts. Summary: forest 0.03x MicroHAR's latency, 0.47x RAM, 2.25x flash,
  fits 15/16, in time 15/16, macro-F1 76.4 vs 79.5. It joins both Pareto fronts (left end), so "LITEWAY-Light, the
  fastest baseline" became "fastest neural baseline". The appendix deployment table stays TFLM-only (no room for
  an 8th column group). Pareto latency axis now uses decade ticks (span > 1000x).

### 11.7 CNN-HAR finished, all baselines in the paper (2026-11-23)

- CNN-HAR UMAFall (last dataset) done: all 8 models x 16 datasets x 3 seeds finished. CNN-HAR mean macro-F1 80.0
  (MicroHAR 79.5). It does not fit the board on UMAFall, so costs and Pareto fronts are unchanged.
- Mean macro-F1 vs MicroHAR (better on n of 16): TinierHAR 80.3 (+0.8, 9), CNN-HAR 80.0 (+0.5, 7), TinyHAR 79.7
  (+0.2, 5), MicroHAR 79.5 (rank 4 of 8), LITEWAY-Light 79.0 (-0.5, 6), random forest 76.4 (-3.1, 5), LITEWAY 76.1
  (-3.3, 4), MLP-HAR 76.1 (-3.3, 1). Spread over all models 4.1 points.
- On the datasets where they fit (what the Pareto point averages): CNN-HAR +2.2 (8 datasets: all with C <= 12 except
  w-HAR), TinyHAR +0.6, TinierHAR +0.2. So the fronts above MicroHAR are flattered by the subset they fit on.
- Paper: 6.1 TODO replaced (baseline macro-F1), 6.4 TODO replaced (fronts, subset caveat, latency cost of the
  models ahead of MicroHAR), "Pending" notes dropped from three captions. New keys `mean/<tag>/f1`,
  `vsmh/<tag>/{delta,better,fit/delta}`, `mean/best/*`, `gm/rf/*` from `paper_results.py`.

### 11.8 Random forest with uint8 leaves (2026-11-23, replaces the float32 numbers of 11.6 in the paper)

- Why: the networks are int8, the forest stored float32 leaf probabilities (4 B x classes per leaf), which was most of
  its flash and made WEAR overflow (1,251 KB of trees, 18 classes x 14,558 leaves). Now uint8 (p x 255 rounded),
  votes summed as uint32, thresholds stay float32 (features have very different scales, thresholds are half of only
  8 B per split node). Reference `predict_flat_batch(quantized=True)` in `baselines/random_forest.py`.
- Python check (`mcu/forest/check_quant.py`, fold 0 test windows, seed 1, `mcu/results/forest_quant_check.csv`):
  3 of 24,856 predictions change (USC-HAD, UMAFall, DSADS one each), macro-F1 change at most 0.17 points (UMAFall
  -0.17, USC-HAD -0.06, DSADS +0.04). The float path reproduces the run's fold-0 test macro-F1 exactly (WISDM).
- Board (`run_all.sh`, `mcu/results/nrf5340_forest.csv`; float32 kept in `nrf5340_forest_float32.csv`): all 16 fit,
  every prediction matches the quantized reference. Tree data 62-483 KB (was 120-949), firmware 110-519 KB (WEAR
  largest, 1.26 ms, 8.2 KB RAM). Latency within +-4 % of float32, RAM unchanged.
- Paper: forest fits and meets the budget on 16/16, flash 1.27x MicroHAR (was 2.25x), latency 0.03x, RAM 0.47x.
  5.4 says leaves are 8-bit like the networks' weights, with the 3/24,856 and 0.17-point numbers (`mcu/rf/quant/*`).
  6.3 and 6.4 sentences that relied on WEAR not fitting or on MicroHAR being the only model to fit everywhere fixed.
  Macro-F1 stays the float forest's, like the networks' (int8 macro-F1 for all models is a later step).

### 11.9 Forest parameters in the summary table (2026-11-23)

- Params of the random forest = split thresholds (internal nodes) + leaf probabilities (leaves × K), from
  `mcu/results/nrf5340_forest.csv`. Feature indices and tree layout not counted.
- 22k (SAD) to 277k (WEAR) values per forest, geometric mean **35×** MicroHAR's parameters (4× SAD to 210× UniMiB-SHAR).
- MACs stay "--": the forest computes features and compares, no multiply-accumulates. A rough op count
  (10 passes over the window per channel + 800 comparisons) would be ~0.15× MicroHAR's MACs, not comparable.
- Checked: board latency times `extract_features()` + `predict()` together (mcu/forest/src/main.c), RAM counts the
  window, column copy, features and votes, flash is the whole firmware. Feature computation is part of every number.
- Verdict: table shows 35× for the forest's params, caption defines it. Section 5.4 now says latency includes features.

### 11.10 Take-away message, checked per dataset (2026-11-23)

- Latency: MicroHAR lowest of all neural models on 16/16, next fastest 3.32–4.61× (`nn/latency/next/*`).
- Peak RAM: lowest of all neural models on 16/16, next leanest 1.32–1.93× (`nn/ram/next/*`).
- Flash: smallest neural firmware on 13/16; LITEWAY-Light up to 5 % smaller on UMAFall, PAMAP2, SAD.
- Fits and in time on all 16: among neural models only MicroHAR (LITEWAY-Light 15, LITEWAY 13). LITEWAY and
  LITEWAY-Light also fit on all 16, so "only neural model that fits everywhere" would be wrong.
- Macro-F1: 79.5, rank 4 of 8, 0.8 below TinierHAR. Better than LITEWAY-Light on 10/16, LITEWAY on 12/16, RF on 11/16.
- Random forest: faster and leaner in RAM on 16/16, more flash on 10/16, −3.1 points.
- In the paper: introduction, end of 6.4, 6.1 (LITEWAY and RF counts), discussion opening and 8.2 with BayaHAR
  (`bayahar`, ISWC 2026) as the backbone/adaptation argument. paper_results.py fails if another neural model ever
  meets the budget on all datasets.

### 11.11 Int8 post-training quantization of the trained models: pipeline and pilot (2026-11-23)

Pipeline `mcu/ptq/` (driver `run.py` in the micro-har env, `worker.py` in HARena's `.venv-litert`, `score.py`):
per dataset, seed and fold the trained `model_split_i.pt` goes through the same export as the board deployments
(MicroHAR in the deployment layout, baselines with HARena's lowerings), litert-torch, AI Edge Quantizer static int8
with per-channel weights and FP32 graph input/output (HARena's recipe), calibrated on 256 training windows of the
fold (seeded), then runs on every test window in the LiteRT interpreter. Forest: uint8 leaves in the driver.
Results per fold in `mcu/ptq_results/<model>/<dataset>_seed<s>_fold<i>.json`, scored into `mcu/results/ptq.csv`.

Checks built in: float PyTorch predictions reproduce the run's own test confusion matrices (True on every pilot
fold, the scorer reproduces UTD-MHAD seed 0 pooled F1 72.47 exactly), and the float32 TFLite model agrees with
PyTorch on the first 200 test windows (1.0 on every pilot fold), so all changes come from quantization.

Pilot, agreement int8 vs float predictions (fold 0, seed 0):

| Model | HAPT | PAMAP2 |
|---|---:|---:|
| MicroHAR | 0.984 | 0.933 |
| LITEWAY-Light | 0.970 | 0.936 |
| LITEWAY | 0.844 | 0.708 |
| TinierHAR | 0.952 | 0.891 |
| TinyHAR | 0.993 | 0.993 |
| MLP-HAR | 0.114 | 0.055 |
| CNN-HAR | 0.957 | 0.962 |

- MLP-HAR collapses: its LayerNorms become int8 MEAN, SQUARED_DIFFERENCE, RSQRT, int8 logits correlate −0.23 with
  float (HAPT fold 0). This is what the deployed int8 MLP-HAR computes, not a pipeline error.
- UTD-MHAD seed 0, all folds: MicroHAR 72.5 → 69.1 (−3.3), LITEWAY-Light 71.6 → 69.7 (−1.9).
- Calibration size barely matters (UTD-MHAD, MicroHAR 68.7 / 69.1 / 68.2 with 64 / 256 / 1024 windows).
- Cost: PAMAP2 fold 0, all seven models, 275 s (CNN-HAR and TinyHAR dominate). HAPT fold ~1 min.
- Verdict so far: PTQ costs MicroHAR a few points on small folds. Needs the full run before any paper claim.

### 11.12 Int8 PTQ, full run (2026-11-23, mcu/results/ptq.csv)

Mean macro-F1 over datasets, float → int8 (Δ), prediction agreement:

| model | datasets | float | int8 | Δ | agree |
|---|---|---|---|---|---|
| CNN-HAR | 16 | 80.0 | 78.5 | −1.5 | .965 |
| MicroHAR | 16 | 79.7 | 77.6 | −2.1 | .941 |
| LITEWAY-Light | 16 | 79.3 | 75.5 | −3.8 | .919 |
| TinierHAR | 15 | 80.5 | 76.2 | −4.3 | .922 |
| TinyHAR | 6 | 78.0 | 77.9 | −0.1 | .976 |
| LITEWAY | 16 | 76.1 | 60.9 | −15.2 | .728 |
| MLP-HAR | 16 | 76.1 | 4.1 | −72.1 | .115 |
| Random forest (leaves only, superseded) | 16 | 76.4 | 76.4 | −0.0 | 1.000 |
| Random forest (full int8, 11.13) | 16 | 76.4 | 75.9 | −0.5 | .974 |

- Random forest (leaves only, superseded by 11.13): no loss because only the leaf probabilities are quantized (uint8, as on the board). Features and split thresholds stay float32, so every window reaches the same leaves, and the uint8 rounding (≤ 1/510 per leaf) only flips the argmax on near-ties. Lowest fold agreement .9954. Only 2 seeds score because seed-0 forests of some datasets lack saved trees.
- Float = run: the forest's 7 mismatching folds are 12 of 666,978 windows (float ties). MicroHAR and LITEWAY-Light fail the check on 24 and 27 folds, almost all MHEALTH, about 1,000 windows of 693,501 each. TinierHAR has 1 window. To check before using the MHEALTH int8 numbers.

### 11.13 Random forest quantized like the networks (2026-11-23, mcu/results/ptq.csv)

- Why: 11.8 and 11.12 quantized only the leaves (uint8) and kept the features and thresholds float32. That isn't the
  networks' precision. Now `quantize_forest`/`predict_int8` in `baselines/random_forest.py` follow AI Edge
  Quantizer's static int8 recipe:
  - The input window is int8 per tensor (asymmetric, range includes 0, scale = range/255, round half away), the
    same rule as `tensor_zp_scale_from_min_max` and TFLite QUANTIZE.
  - The ten features are computed in integer from the int8 window (int64 accumulators, exact integer sqrt), then
    requantized to int8 per feature with a fixed-point multiplier (int32 mantissa, shift, round half up).
  - Thresholds are int8 in their feature's scale: q_t = floor(t/s) + zp, split q_x <= q_t.
  - Leaves stay uint8, votes are summed as integers.
  - Calibration uses the same 256 training windows per fold as the networks (`mcu/ptq/run.py`).
  - The one deviation: one scale per feature instead of per tensor, since the ten statistics differ by orders of
    magnitude, like the output channels of a layer.
- Checks (HAPT seed 1 fold 0): the dequantized int8 features are off by 1.8 % of each feature's std on average
  (max 8.6 %), 8 % of feature values saturate, the median feature takes 81 distinct int8 values. Shifting every
  threshold by +3 steps drops agreement from .994 to .970, so the int8 path is really used.
- Result, all folds (2 seeds on UMAFall, PAMAP2 and SAD, missing seed-0 trees): float 76.4 → int8 75.9 (−0.5),
  agreement .974 (lowest fold .79), leaves-only agreement .9999.
  - Per dataset, Δ is between −0.9 and +1.0 except USC-HAD at −6.2.
  - USC-HAD hurts all models (MicroHAR −3.2, CNN-HAR −3.7, LITEWAY-Light −8.9, TinierHAR −7.3, LITEWAY −28.7).
    Its standardized channels (std ≈ 1) have calibration outliers to −29, so the per-tensor input scale is
    0.18, about 5 int8 steps per std. That's a property of the shared input quantization, not of the forest.
- Ranking of PTQ loss: TinyHAR −0.1, forest −0.5, CNN-HAR −1.5, MicroHAR −2.1, LITEWAY-Light −3.8, TinierHAR −4.3,
  LITEWAY −15.2, MLP-HAR −72.1. The forest's int8 F1 (75.9) stays below MicroHAR's (77.6).
- Old leaves-only files: `mcu/ptq_results_rf_leaves_only/`. Board firmware still uses float features and thresholds
  (`mcu/forest/gen_forest.py`), so its latency and flash are not yet the int8 forest's (steps 3 to 5).

### 11.14 Int8 forest firmware (2026-11-24, mcu/forest)

- `src/forest_int8.h` holds the C inference used by both the board (`main.c`) and the host check (`host_test.c`).
  - The float32 window is quantized with roundf(x / scale) + zp, then the integer features (int32 sums, int64
    spread, bitwise isqrt64) are requantized to int8 per feature with an int32 mantissa and shift.
  - Nodes are 5 B: an int16 feature, an int8 threshold and an int16 next index. Leaves are uint8 and votes uint32.
  - RAM: the float32 window, an int16 channel copy, int8 features and the votes.
- `gen_forest.py` now takes `--datasets-dir`, because it calibrates on the same fold training windows as
  `mcu/ptq/run.py` (`fold_data`). The board window is the fold's first real test window (before: N(0,1) noise),
  and the board checks all int8 features exactly (CSV column `feature_mismatches`, was `max_feature_error_ppm`).
- Python `quantize_input` now rounds in float64 from the float32 quotient, so it equals C roundf at .5 edges.
  The PTQ forest rerun after this change is unchanged: 76.4 → 75.9.
- Host bit-exactness (`host_test.sh`, seed 1 fold 0, all test windows up to 5000, 16 datasets): 0 feature
  mismatches of 3.9 M and 0 class mismatches of 24,856.
- Build (WEAR, largest): model data 408,088 B (uint8-leaves forest 494,6xx B, see `nrf5340_forest_uint8_leaves.csv`),
  firmware FLASH 445,292 B (was 519 KB), RAM 21,472 B.
- Board numbers pending (`run_all.sh` writes `mcu/results/nrf5340_forest.csv`). Until then `paper_results.py` finds
  no forest CSV, so don't regenerate the paper.

### 11.15 PTQ: seed-0 forests retrained, MHEALTH subject ids remapped (2026-11-24)

- Seed-0 forests of UMAFall, PAMAP2 and SAD were retrained with saved trees (old runs in `runs_backup/`). Test
  confusions are identical to the old runs on every fold, so the float F1 is unchanged. Forest int8: 3 seeds on 16
  datasets, 76.4 → 75.9 (−0.5), unchanged.
- MHEALTH mismatch (11.12) explained:
  - MicroHAR and LITEWAY-Light were trained on MHEALTH on 2026-11-18 from another download (findings 6.1 and 9.x).
    All other models were trained later on the SSD copy.
  - whar-datasets numbers subjects in file-listing order, so the two copies hold the same 10 subjects with permuted
    ids. The windows per subject are the same set and all distinct (407, 422, … 452): id 2 has 407 windows in the
    old copy and 452 on the SSD.
  - The PTQ evaluation on the SSD therefore tested fold i of these two models on a subject they had trained on.
    Example: MicroHAR fold 0 float accuracy was .985 in PTQ against .781 in its run.
- Fix: `WharData(subject_map=...)` renames ids before the folds are drawn. `mcu/ptq/run.py` derives the map from
  the windows per subject (run vs data) and loads the data per id group. Data and runs that already agree are
  unaffected.
  - After the fix, the test subjects match. 38 (MicroHAR) and 79 (LITEWAY-Light) of 13,044 MHEALTH test windows
    still differ from the run. These are likely session ids (also listing order), which change the validation split
    and with it the normalization statistics. There is no test leak.
  - Old files are in `mcu/ptq_results_mhealth_wrong_ids/`.
- Paper float F1 is not affected: each run is evaluated on its own held-out subjects. Only per-fold pairing across
  the two copies differs, as noted in 6.1.
- Corrected PTQ means: MicroHAR 79.5 → 77.4 (−2.1), LITEWAY-Light 79.0 → 75.3 (−3.8). MHEALTH alone: MicroHAR
  94.6 → 94.0, LITEWAY-Light 94.0 → 93.0. The other models are unchanged.

### 11.16 Int8 forest on the board (2026-11-24, mcu/results/nrf5340_forest.csv)

- All 16 datasets: predicted = expected and 0 int8 feature mismatches against `predict_int8`, on a real test window.
- Against the uint8-leaves forest (`nrf5340_forest_uint8_leaves.csv`):
  - Firmware flash is 10–24 % smaller (WEAR 519 → 435 KB, HHAR 298 → 226, WISDM 221 → 169).
  - RAM is 0.2–2 KB smaller: int16 channel and int8 features instead of float.
  - Latency is 5–40 % higher (UP-Fall 1.61 → 2.23 ms, SAD 5.20 → 6.74, UMAFall 13.1 → 15.3), except WISDM −8 %.
    The cost is per sample: roundf(x / scale) and int16 select, plus a bitwise 64-bit isqrt per channel. The M33's FPU
    made the float features cheap, so the int8 forest pays for integer emulation. The latency stays in the
    milliseconds, still a small fraction of MicroHAR's.
- Against MicroHAR: forest flash is larger on 8/16 (was 10/16): HAPT, HHAR, UCI-HAR, UniMiB-SHAR, UP-Fall,
  USC-HAD, WEAR, WISDM. The median flash ratio is 1.00×, and the median latency ratio is 0.032×.
- The paper still shows the uint8-leaves forest until `scripts/paper_results.py` and `mcu/paper_mcu.py` are rerun
  and the 5.4 text is updated (next step).

### 11.17 Int8 forest and PTQ macro-F1 in the paper (2026-11-24)

- `paper_results.py`:
  - New `tables/ptq.tex` (appendix Table 10, table*): FP32 and int8 per dataset × model, in summary order, "fails"
    where any fold's int8 model doesn't run, and a last row with Δ and the dataset count. FP32 is the run's value,
    as in Fig. 5. The PTQ float reproduces it within 0.1 points (MHEALTH MicroHAR −0.09, LITEWAY-Light +0.07,
    forest float ties ≤ 0.02).
  - Table 4 gets an Int8 column (mean Δ, dataset count as superscript when < 16, not bolded) and tabcolsep 1 pt.
  - New `ptq/...` variables.
- `paper_mcu.py`: the leaves-only `mcu/rf/quant/*` keys are gone. Forest keys now come from the int8 board CSV.
- Int8 failures:
  - TinyHAR's int8 model fails on 182 of 462 folds (10 datasets incomplete) and TinierHAR's on 22 of 24 UTD-MHAD
    folds.
  - All of them are TFLite's int8 DIV check (`data[i] != zero_point`): a divisor quantizes to zero.
- Text:
  - 5.4: the forest is quantized like the networks, and every fold model is PTQ-evaluated (both refer to appendix
    A.x `sec:app-ptq`).
  - 6.3:
    - Forest flash is 1.06× geometric mean and larger on 8/16.
    - The drop paragraph: MicroHAR −2.1 (2nd of the 5 neural models that run everywhere, after CNN-HAR −1.5),
      LITEWAY-Light −3.8, TinierHAR −4.3, LITEWAY −15.2, MLP-HAR collapses to 4.1.
    - After int8, MicroHAR is 2.1 ahead of LITEWAY-Light and better on 13/16.
  - Pareto flash sentence reworded. Intro: "8 of the 16 datasets".
- The flash front is still CNN-HAR and MicroHAR. Discussion and abstract claims about the forest ("more flash on N",
  "less accurate") still hold via variables.

### 11.18 Table 4 Int8 column relative to MicroHAR (2026-11-24)

- The Int8 column is now like ΔF1. MicroHAR's row shows its absolute int8 mean (77.4). Every other model shows its
  mean int8 F1 minus MicroHAR's int8 F1 on the datasets where it fits (tflm_status ok) and its int8 model runs.
  The superscript gives that count when it's below Fits. Bolded as max with MicroHAR = 0.
- Values:

  | Model | Int8 vs MicroHAR | Datasets |
  |---|---|---|
  | CNN-HAR | +4.6 | 8 |
  | TinyHAR | −2.7 | 3 of 12 fitting |
  | MLP-HAR | −73.4 | |
  | TinierHAR | −1.3 | 11 of 12 |
  | LITEWAY | −16.4 | |
  | LITEWAY-Light | −2.1 | |
  | Random forest | −1.4 | |

  CNN-HAR is ahead because it fits only the 8 datasets with the fewest channels, where its float lead is
  already +2.2.
- "(ours)" removed from Table 4 (it stays in the appendix PTQ header). "In time" renamed "Timely".

## 14. Ablations for Section 7 (plan 2026-11-24)

Variants against `micro-har`, 3 seeds: short view only (`multi_scale=false,n_mix=1`), long view only
(`multi_scale=false`), ReLU after Stem 1 (`stem1_linear=false`), `view_pool=mean`, `view_pool=attention` on all
16 datasets; r = 4 (`virtual_sensors=4`) on the 7 datasets where the pow2 rule gives r = 8 (r = 4 is impossible
with 3 channels). Shortcuts, full convolutions, and LeakyReLU are argued from cost, not rerun.

### 14.1 r = 4 instead of 8, seed 0 only (interim, 2026-11-24)

| Dataset | MicroHAR | r = 4 | Δ |
|---|---|---|---|
| MotionSense | 93.0 | 93.0 | -0.0 |
| MHEALTH | 94.2 | 92.8 | -1.4 |
| UMAFall | 59.3 | 59.9 | +0.6 |
| UP-Fall | 60.5 | 61.6 | +1.1 |
| DSADS | 89.6 | 89.1 | -0.5 |
| PAMAP2 | 81.8 | 82.4 | +0.6 |
| SAD | 99.5 | 96.8 | -2.7 |

Mean -0.3 points, 3 better / 3 worse / 1 tie. Verdict pending seeds 1 and 2: on one seed r = 8 is not clearly
better, unlike the earlier cap-32 runs (about -2.5 on DSADS and PAMAP2, findings 6.2-6.4, sqrt rule).

### 14.2 All ablations, 3 seeds (2026-11-27)

Pooled macro-F1, mean over seeds 0-2, as the difference to MicroHAR (points). Costs from the kernel cost model
(`latency.micro_har_ms` with the variant's config) and parameter counts of the built model, geometric mean of the
ratio to MicroHAR. MicroHAR's seed SD: median 0.71, max 2.64 (w-HAR).

| Dataset | C | MicroHAR | short only | long only | ReLU Stem 1 | mean pool | attn pool | r = 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WISDM | 3 | 78.4 | -1.9 | -2.0 | +0.4 | +1.9 | +1.5 | |
| UniMiB-SHAR | 3 | 53.9 | -8.0 | -2.7 | +0.1 | +0.4 | -0.6 | |
| HAPT | 6 | 81.9 | -0.2 | -0.4 | -1.2 | +0.1 | -0.1 | |
| UTD-MHAD | 6 | 71.5 | -1.0 | -2.4 | -1.2 | +3.5 | +2.6 | |
| USC-HAD | 6 | 76.3 | -1.3 | +0.3 | +1.3 | +0.5 | +0.8 | |
| HHAR | 6 | 81.8 | -2.8 | -2.0 | -0.1 | -1.1 | +0.4 | |
| w-HAR | 7 | 72.6 | +4.1 | +1.3 | +4.0 | +5.9 | +4.8 | |
| UCI-HAR | 9 | 94.7 | -0.7 | -0.1 | -0.4 | -0.8 | +0.2 | |
| WEAR | 12 | 86.9 | -1.2 | -0.3 | -0.1 | -0.5 | -0.7 | |
| MotionSense | 18 | 92.0 | -0.5 | +0.1 | +1.0 | -0.7 | -0.6 | (seed 0 only) |
| MHEALTH | 23 | 94.7 | -1.8 | -1.2 | -1.7 | -2.3 | -2.1 | -1.7 |
| UMAFall | 39 | 57.9 | -1.9 | +0.6 | +1.1 | -3.3 | -1.4 | +0.6 |
| UP-Fall | 42 | 59.6 | -0.2 | -0.3 | -0.5 | -0.5 | -0.4 | +0.4 |
| DSADS | 45 | 89.7 | -1.3 | -0.7 | +0.8 | +0.1 | -0.1 | -0.4 |
| PAMAP2 | 52 | 81.1 | +1.6 | +0.7 | +0.5 | -0.2 | +1.2 | -0.0 |
| SAD | 60 | 98.8 | -1.6 | -0.6 | -0.3 | -0.8 | +0.3 | -0.9 |

| Variant | n | mean Δ | median Δ | better / worse | est. latency | params |
|---|---:|---:|---:|---|---:|---:|
| short view only | 16 | -1.18 | -1.26 | 2 / 14 | x0.65 | x0.64 |
| long view only | 16 | -0.61 | -0.38 | 5 / 11 | x0.94 | x0.77 |
| ReLU after Stem 1 | 16 | +0.23 | -0.01 | 8 / 8 | x1.00 | x1.00 |
| mean pooling | 16 | +0.14 | -0.32 | 7 / 9 | x1.00 | x1.00 |
| attention pooling | 16 | +0.35 | +0.05 | 8 / 8 | x1.02 (kernels only) | x1.02 |
| r = 4 | 6 | -0.36 | -0.22 | 2 / 3 (1 tie) | x0.96 | x0.55 |

Per-class F1 change by activity group (same grouping and 14 datasets as Fig. activity, `paper_activity.py`):

| Variant | static (34) | periodic (89) | transitions and brief events (32) |
|---|---:|---:|---:|
| short view only | -0.61 | -1.29 | -3.28 |
| long view only | -0.13 | -0.59 | -1.40 |
| ReLU after Stem 1 | +0.26 | +0.50 | -0.28 |
| mean pooling | +0.28 | +0.20 | -0.79 |
| attention pooling | +0.49 | +0.35 | -0.70 |

Notes:
- w-HAR is the outlier: every variant gains 1-6 points there, and its seeds scatter widely (MicroHAR 73.2 / 72.8 /
  71.8, mean pooling 71.9 / 88.5 / 75.1). Without w-HAR, mean pooling is -0.24 and attention pooling +0.05.
- "Short view only" (`n_mix=1`) also drops two mixing blocks, so it is the cheaper, shallower model, not just the
  other readout; "long view only" is the same encoder without the short-view readout.
- r = 4 misses MotionSense seeds 1-2: the batch-2 command left motion_sense out of `--only` (my mistake). Rerun:
  `uv run python scripts/run_paper_datasets.py --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" --only motion_sense --models "micro-har+virtual_sensors=4"`.

Verdicts:
- Two views: supported. Both single-view variants lose on average and on most datasets, and the loss concentrates
  on transitions and brief events (long only -1.4, short only -3.3, static -0.1 / -0.6). The long view alone costs
  0.61 points for 6 % latency.
- Linear Stem 1: no accuracy effect without shortcuts (median -0.01, 8/8), same cost. Keep linear (simpler, the
  shortcut-era 1.7-point gap does not reappear); the Section 7 text that cites that gap must be reworded.
- Max pooling: mean and attention pooling are within seed noise overall (medians -0.32 / +0.05), but both lose
  about 0.7-0.8 on transitions and brief events, as expected for averaging out a brief response. Attention adds
  operators whose on-board cost the kernel-only estimate understates; keep max pooling.
- r = 8 vs r = 4: r = 8 is only slightly better (-0.36 for r = 4, mixed signs) while r = 4 has 45 % fewer
  parameters at about the same latency. Under the efficiency-first goal this argues for r = 4 on many channels;
  decision open, finish MotionSense first.

### 14.3 MotionSense r = 4 rerun: exFAT extraction crash fixed (2026-11-27)

- The rerun of seeds 1-2 rebuilt the MotionSense cache on the SSD and crashed in whar-datasets' nested-archive
  extraction: its os.walk lists "._x.zip" sidecars, extracting x.zip deletes it and macOS its sidecar, and the walk
  then opens the vanished file. The crash left a half-extracted cache, so the retry failed in parsing instead.
- Fix in `src/micro_har/data.py`: the extraction module gets an `os` whose walk skips "._" files and `__MACOSX`.
  Reproduced on the SSD with a nested zip and xattr sidecars: unpatched fails with the same error after one of three
  inner zips, patched extracts all three. The broken cache must be deleted before the rerun.

### 14.4 r = 4 complete with MotionSense, and what to change in MicroHAR (2026-11-27)

MotionSense seeds 1-2 rerun after the fix in 14.3. r = 4 against MicroHAR's r = 8 on the 7 datasets with C >= 16,
3 seeds each (pooled macro-F1 per seed; params of the built model; latency from the kernel cost model):

| Dataset | C | r = 8 seeds | r = 4 seeds | Δ | params r = 8 | params r = 4 | params LW-Light | ms r = 8 | ms r = 4 |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| MotionSense | 18 | 93.0 / 92.1 / 90.8 | 93.0 / 93.0 / 91.6 | +0.58 | 2,638 | 1,550 | 3,549 | 26.6 | 25.0 |
| MHEALTH | 23 | 94.2 / 95.4 / 94.4 | 92.8 / 94.6 / 91.5 | -1.74 | 3,861 | 2,165 | 4,620 | 33.2 | 31.5 |
| UMAFall | 39 | 59.3 / 59.6 / 54.8 | 59.9 / 56.4 / 59.1 | +0.56 | 5,263 | 2,927 | 7,374 | 188.1 | 183.6 |
| UP-Fall | 42 | 60.5 / 59.3 / 58.9 | 61.6 / 57.4 / 60.9 | +0.42 | 4,819 | 2,643 | 7,746 | 24.1 | 23.1 |
| DSADS | 45 | 89.6 / 89.4 / 90.1 | 89.1 / 89.8 / 89.0 | -0.41 | 6,043 | 3,259 | 8,514 | 32.3 | 31.0 |
| PAMAP2 | 52 | 81.8 / 82.8 / 78.8 | 82.4 / 81.0 / 79.8 | -0.03 | 5,837 | 3,213 | 9,492 | 124.8 | 122.1 |
| SAD | 60 | 99.5 / 98.4 / 98.4 | 96.8 / 97.7 / 99.0 | -0.94 | 5,455 | 2,959 | 10,638 | 82.1 | 79.1 |

Mean -0.22, median -0.03, 3 better / 3 worse / 1 tie; params x0.55, estimated latency x0.96. All differences are
within the seed spread except perhaps MHEALTH (r = 4 below r = 8 on every seed pairing but one).

Verdict on the main architecture:
- r = 4 for C >= 4 (drop r = 8): recommended under the efficiency-first goal. It halves the parameters on the 7
  many-channel datasets (from 0.56-0.74x to 0.30-0.47x of LITEWAY-Light) and trims latency, for -0.22 mean macro-F1
  (about -0.1 on the 16-dataset mean). The rule simplifies to r = 2 below 4 channels, else 4. The current r = 8 runs
  become the ablation, so no new training is needed. Still needed if adopted: TFLM board measurements and PTQ for
  the 7 datasets, then regenerate all paper numbers; rewrite 4.6 (no 2√C), the R2/3.1 wording, Table 2, Sec. 7.
- Two views, linear Stem 1, max pooling: keep (14.2). None of the alternatives is better beyond seed noise, and the
  two pooling alternatives lose on transitions and brief events.

### 14.5 Robustness checks for all ablations (2026-11-27)

Without w-HAR (the noisy outlier), mean / median Δ: short only -1.53 / -1.31, long only -0.74 / -0.41, ReLU Stem 1
-0.03 / -0.13, mean pooling -0.24 / -0.48, attention pooling +0.05 / -0.06 (15 datasets); r = 4 unchanged
(-0.22 / -0.03, 7 datasets). Per activity group, r = 4: static -0.77 (18 classes), periodic -0.41 (44),
transitions and brief events +1.53 (11, mostly UMAFall and UP-Fall falls). Verdicts of 14.2 and 14.4 unchanged.

### 14.6 Decision: r = 4 becomes MicroHAR's cap; board measurements (2026-11-27)

Decided with the user: fusion width capped at 4 (r = 2 below 4 channels, else 4); linear Stem 1 and max pooling stay.
The r = 8 runs become the ablation. No new training: the r = 4 runs (`micro-har+virtual_sensors=4`) exist for the 7
datasets with C >= 16, and the other 9 already use r <= 4. ReLU after Stem 1 is not adopted and leaves the
ablation table (14.5: -0.03 without w-HAR, same cost after fusion into the convolution).

Export: `mcu/tflm/deploy.py` and `export_case.py` now take `micro-har+<options>`, with one view (`multi_scale=false`,
short alone with `n_mix=1`) and attention on the long view (1x1 score conv -> SOFTMAX -> one BATCH_MATMUL); all
match the training module to 1.2e-7. `mcu/ptq/run.py` and `worker.py` accept the same specs.

Full TFLM deployments, r = 4 vs r = 8 (`mcu/tflm_results/main/experiments/micro-har+virtual_sensors=4/`):

| dataset | ms r=8 | ms r=4 | ratio | arena KB | flash KB |
|---|---|---|---|---|---|
| DSADS | 85.3 | 78.0 | 0.915 | 32.9 -> 32.4 | 198 -> 194 |
| MHEALTH | 87.1 | 79.4 | 0.912 | 27.8 -> 27.3 | 173 -> 170 |
| MotionSense | 69.1 | 62.9 | 0.910 | 22.9 -> 22.4 | 164 -> 162 |
| PAMAP2 | 322.7 | 307.1 | 0.952 | 98.3 -> 97.8 | 268 -> 264 |
| SAD | 218.7 | 201.0 | 0.919 | 64.1 -> 63.6 | 235 -> 231 |
| UMAFall | 486.2 | 462.4 | 0.951 | 132.3 -> 131.8 | 281 -> 277 |
| UP-Fall | 63.9 | 58.4 | 0.914 | 28.0 -> 27.5 | 190 -> 187 |

Measured 0.91-0.95x (estimate 0.96x), so the fusion and the larger classifier cost more on the board than the kernel
model says.

**PTQ (int8, 7 datasets x 3 seeds, all 201 folds, float reproduces every run):** mean int8 macro-F1 81.66 with r = 4
vs 81.55 with r = 8; drop float -> int8 -0.07 vs -0.39. Per dataset int8 r = 4 / r = 8: MotionSense 90.7 / 91.6,
MHEALTH 92.6 / 94.0, UMAFall 58.2 / 56.4, UP-Fall 60.4 / 59.7, DSADS 89.7 / 89.9, PAMAP2 80.9 / 80.2, SAD 99.2 / 99.0.
After quantization r = 4 is no worse than r = 8. (Two DSADS seeds first failed: parallel jobs raced on the dataset
cache and whar-datasets tried to re-download through a browser; rerun serially, fine.)

**Switch, 2026-11-27:**
- `config.py`: pow2 rule r = 2 below 4 channels, else 4 (`MANY_CHANNELS` removed).
- `scripts/migrate_r4.py` (moves only, manifest `docs/migrate_r4_manifest.json`, 636 moves): on the 7 datasets every
  micro-har run, board result, and PTQ result trained or measured with the old automatic r = 8 now carries
  `virtual_sensors=8` in its name (`micro-har+virtual_sensors=8`, `micro-har+multi_scale=false,virtual_sensors=8`,
  ...), and `micro-har+virtual_sensors=4` became `micro-har`. Checkpoints load under the new names. First pass missed
  run names with underscores in their options (fixed, `--runs-only` second pass).
- So the other ablations on these 7 datasets are r = 8 variants, and their deltas there are against MicroHAR with
  r = 8 (paper 7 comment).
- Kernel bench: MicroHAR re-measured on the 7 shapes (`gen_ops.py --set micro --datasets ...`); the r = 8 rows of
  these and HuGaDB are kept as `microhar_r8` / `microhar_unfold_r8` and validated as their own held-out set
  (tests/test_latency.py, 72 pairs). **Firmware drift:** the current bench build runs identical operators 2.6 %
  slower (0.99-1.05) than the 2026-11-17 rows, also when rebuilt with the full original operator list, so it is not
  the operator count (same drift as 11.1). The original rows are kept; the 7 new shapes carry the drift, which raises
  the paper's MicroHAR validation error (max 7.5 -> 8.9 %, mean 4.5 -> 6.1 %).
- TFLM `micro-har-direct` PAMAP2 re-measured with r = 4 (408.4 ms, direct / deployment 1.33x); peak_tensors.csv
  regenerated.

**Ablations on the board (full TFLM, 16 datasets, relative to the MicroHAR they were trained against, i.e. r = 8 on
the 7 many-channel datasets):**
- Short view only: 0.63-0.81x, median 0.65 (the 0.80x cases are the 4-stride datasets PAMAP2, UMAFall, USC-HAD,
  w-HAR, where the unstrided blocks run on fewer positions).
- Long view only: 0.88-0.97x, median 0.92.
- Attention on the long view: 1.02-1.06x, median 1.04. Graph: CONV 1x1 -> RESHAPE -> SOFTMAX -> BATCH_MATMUL, all
  int8, no float fallback (the estimate was 1.02x).
- Four cases first failed with "J-Link exited before result completion" (probe, not the model); rerun fine.

**Paper numbers regenerated** (all five generators). Main changes: mean MicroHAR macro-F1 79.5 -> 79.4, mean delta vs
LW-Light +0.5 -> +0.4, wins 10 -> 9 of 16; parameters vs LW-Light geometric mean 0.67 -> 0.52 (min 0.48 -> 0.26);
TFLM latency ratio max 0.30 -> 0.28, MicroHAR max 486 -> 462 ms; PTQ drop 2.1 -> 2.0. Per dataset (delta vs LW-Light):
PAMAP2 -3.0, DSADS -1.7, MHEALTH -1.0, SAD -0.8, UP-Fall -0.4, MotionSense +1.3, UMAFall +0.5. Activity groups (vs
LW-Light, `paper_activity.py --from-csv`, the other 9 datasets are no longer cached on the SSD): static -1.0 -> -1.4,
periodic +0.3 -> +0.1, transitions +6.1 -> +6.5, falls -0.3 -> +0.4.
- Text: 4.4 (multiple of four), 4.6 (r = 4, no 2 sqrt(C)), Table 2 (r in {2, 4}), 7 (r = 8 is the ablation).
  Section 7 numbers still open.

### 14.7 Section 7 filled from the ablations (2026-11-27)

`scripts/paper_ablation.py` writes `tables/ablation.tex` and `variables-ablation.tex` (keys `abl/<variant>/...`).
Reference per dataset is the MicroHAR the variant was trained against (r = 8 on the 7 wide datasets, see 14.6);
latency is the full TFLM deployment on the board (geometric mean of ratios), parameters from the built models,
activity groups from per-class F1 as in `paper_activity.py` (class names from the cache, else from
figures/activity.csv where it lists every class).

| variant | n | params | board latency | mean | median | w/o w-HAR | W/L | static | periodic | brief |
|---|---|---|---|---|---|---|---|---|---|---|
| short view only | 16 | 0.65 | 0.68 | -1.18 | -1.26 | -1.53 | 2/14 | -0.61 | -1.29 | -3.28 |
| long view only | 16 | 0.78 | 0.93 | -0.61 | -0.38 | -0.74 | 5/11 | -0.13 | -0.59 | -1.40 |
| r = 8 (C >= 16) | 7 | 1.82 | 1.08 | +0.22 | +0.03 | +0.22 | 4/3 | +0.77 | +0.41 | -1.53 |
| mean pooling | 16 | 1.00 | 1.02 | +0.14 | -0.32 | -0.24 | 7/9 | +0.28 | +0.20 | -0.79 |
| attention pooling | 16 | 1.02 | 1.04 | +0.35 | +0.05 | +0.05 | 8/8 | +0.49 | +0.35 | -0.70 |
| ReLU after Stem 1 (text only) | 16 | 1.00 | 1.00 (fused) | +0.23 | -0.01 | -0.03 | 8/8 | +0.26 | +0.50 | -0.28 |

- Views: against the hypothesis of 7.1, both single views lose most on transitions and brief events; the text now
  says so (the views do not split the activities, the classifier uses both depths together).
- Linear stem: 4.2 no longer calls it "a choice for accuracy"; it now says a fused ReLU costs the same and stays
  within seed spread.
- Full mixing convolutions (`micro-har+full_mix=true`): never trained, left out of the table, TODO in 7.5.
- Mean pooling on the board: added to `deploy.py` (AVERAGE_POOL_2D), all 16 datasets, 1.01-1.02x.
- Wording (user, 2026-11-27): no "earlier version" or "earlier rule" in the paper. 7.2 now presents the shortcuts as a
  common design and the five-dataset result as preliminary runs; 7.3 motivates r = 8 as the next optimized width.
  The caption gives MicroHAR's mean macro-F1 (no reference row, by the user's choice).
- Table 5 now shows board peak RAM (used tensor arena) and flash next to latency (all ratios to the reference
  deployment, geometric means); the median moved to the text. Short view only: RAM 0.78, flash 0.89; long view
  only 0.94 / 0.97; r = 8: 1.01 / 1.02; mean pooling 1.00 / 1.00; attention pooling 1.07 / 1.10 (its extra kernels).

### 14.8 Correction: w-HAR seed spread (2026-11-27)

Earlier notes (14.5) and the paper text said MicroHAR's seeds scatter most on w-HAR. Wrong: MicroHAR is stable there
(73.2 / 72.8 / 71.8, SD 0.7); the variants scatter: attention 78.1 / 81.3 / 72.8 (SD 4.3), mean pooling
71.9 / 88.5 / 75.1 (8.8), long view only 68.9 / 76.9 / 75.7 (4.3). ReLU after Stem 1 is better on all three seeds
(76.1 / 75.6 / 78.1, SD 1.3), so its w-HAR gain is consistent, and attention's on two of three seeds. Both remain
about zero on the other 15 datasets (ReLU -0.03, attention 0.0). Paper 7.4 corrected ("both variants vary widely
between seeds while MicroHAR does not").
- Decision (user, 2026-11-27): keep the linear Stem 1 and max pooling. Section 7 now states the adoption rule (better
  on clearly more datasets than worse, beyond seed spread, at no board cost). ReLU: gain only on w-HAR (all three
  seeds), 0.0 elsewhere, 8/8. Attention pooling: framed as a trade-off (helps on w-HAR, costs latency, RAM, and flash
  everywhere, loses on brief events), not as "no gain".
- ReLU after Stem 1 on the board (deploy.py now supports it, 16 datasets): the ReLU fuses into Stem 1's
  DEPTHWISE_CONV_2D (no extra operator), latency, arena, and flash 1.00x. Table 5 now has a ReLU row and gives each
  delta also without w-HAR in parentheses; Section 7's intro states the adoption rule and why ReLU and attention
  pooling are not adopted; 7.4 explains how attention pooling works (score conv, softmax over time, weighted sum as
  one BATCH_MATMUL). No colons joining clauses (NanoHAR/AGENTS.md); AGENTS.md now forbids "earlier version" and
  lists paper_ablation.py.

### 14.9 Full mixing convolutions, interim (2026-11-27, 14 of 48 runs)

`micro-har+full_mix=true` (all mixing blocks as full 5x1 convolutions), macro-F1 per seed, MicroHAR -> variant:
WISDM (C 3) 79.2/77.8/78.3 -> 82.0/82.3/80.7 (+3.2), UniMiB-SHAR (C 3) 53.8/54.4/53.4 -> 56.6/57.2/56.6 (+3.0),
HAPT (C 6) +0.3 (82.8/79.8/83.9, wide spread), UTD-MHAD (C 6) +0.7, HHAR (C 6) 85.0/82.2 on two seeds (seed 2
running). Parameters x1.28-2.03, estimated latency x1.08-1.15 (cost model, not yet the board; the TFLM export does
not support full_mix yet). Interim: clear and seed-consistent gains on the two 3-channel datasets, small on 6
channels. The 11 remaining datasets have more channels, where the parameter ratio is smaller and the effect unknown.
- **Complete (2026-11-28, 48 runs, trained at r = 4 everywhere, so compared with MicroHAR itself):** mean +0.94,
  median +0.79, better on 13 of 16, +1.07 without w-HAR; per group static +0.36, periodic +1.41, brief +0.26.
  Per dataset (sorted by C): WISDM +3.2, UniMiB-SHAR +3.0 (all seeds above MicroHAR's best), HAPT +0.3, UTD-MHAD
  +0.7, USC-HAD +1.7 (3/3), HHAR +1.5, w-HAR -0.9, UCI-HAR +0.4, WEAR +1.0, MotionSense -0.6, MHEALTH +0.8,
  UMAFall +0.3, UP-Fall +1.1, DSADS -0.4, PAMAP2 +2.4 (3/3), SAD +0.8. Parameters x1.45 (x1.21-2.03), estimated
  latency x1.08-1.20. The only ablation that passes the accuracy half of the adoption rule; adoption depends on
  the board cost (being measured, deploy.py now exports full mixing blocks as CONV_2D on the unfolded view).
- `paper_ablation.py`: variants trained after the cap (no `virtual_sensors=8` runs) are compared with MicroHAR itself.
- **Board (full TFLM, 16 datasets; WISDM rerun after the board was reconnected):** latency x1.27 (x1.17 WISDM to
  x1.32 SAD, DSADS, UP-Fall; cost model x1.08-1.20, so it underestimates full k x 1 convs here), peak RAM x0.80
  (x0.68-0.92), flash x0.90 (x0.79-0.97, smallest on many channels). Fewer bytes despite x1.45 parameters: the full
  conv shares its weights across sensor channels, whereas the folded depthwise filters and their per-channel
  quantization parameters repeat per channel (8.6), and there is no intermediate tensor between depthwise and 1x1.
  UMAFall 599 ms (budget 1.5 s). Paper 7.5 filled with these numbers, decision left open (TODO).
- **Against the baselines (mean pooled macro-F1, 16 datasets, 3 seeds):** full mixing 80.32, TinierHAR 80.26, CNN-HAR
  80.00, TinyHAR 79.66, MicroHAR (separable) 79.38, LW-Light 79.01, forest 76.40, LITEWAY 76.15, MLP-HAR 76.13.
  Full mixing vs LW-Light +1.31 (12 of 16 better; separable +0.37, 9), vs CNN-HAR +0.33 (10), vs TinierHAR +0.06
  (10, a tie). Board cost vs LW-Light (geometric means): full mixing latency 0.32x (max 0.36), RAM 0.34x, flash
  0.78x, params 0.75x; separable 0.25x (max 0.28), 0.42x, 0.86x, 0.52x. So full mixing reaches the accuracy of the
  best baselines at a third of LW-Light's latency and less RAM and flash than the separable MicroHAR.
- **Why full mixing needs less flash and RAM despite x1.45 parameters (PAMAP2, deployed int8 models):** the peak
  tensors are identical (the input QUANTIZE, 78,000 bytes), so the arena difference (100,160 vs 85,472 bytes) is not
  activations. The deployment layout runs each separable block's depthwise filter on the folded view, as D x 8
  channels, so its weights, bias, and per-channel quantization repeat for every sensor channel: depthwise filters
  2,144 output channels (separable) vs 480 (full mixing, only Stem 1 and Stem 2 are depthwise). Filter bytes 15,120 vs
  7,696, per-channel quantization entries 2,198 vs 534 (26 KB vs 6 KB in the file), model 84 KB vs 27 KB. TFLM also
  keeps a 32-bit output multiplier and shift per output channel of every convolution in the arena (persistent
  buffers allocated in Prepare), about 17 KB vs 4 KB here, which with 12 fewer operators (36 vs 24, 8 fewer RESHAPEs)
  explains the 14.7 KB. "Parameters" count unique weights; the deployment stores the folded copies.

### 14.10 Two variants in the paper: MicroHAR and MicroHAR-Full (2026-11-28)

Decided with the user: MicroHAR stays the separable model (all ablations refer to it); MicroHAR-Full
(`micro-har+full_mix=true`) is presented as the second variant. paper_results.py includes it everywhere (results
figure, summary table, Pareto figure, PTQ table, per-dataset results table) under `FULL`; claims about "other neural
models" compare MicroHAR with the baselines only (`OURS` excluded), and MicroHAR-Full gets its own keys
(`mean/full/...`, `vsfull/<baseline>/...`, `gm/full/...`, `full/<ram|flash>/lowest/n`, `full/latency/min|max`).
- Results: mean macro-F1 80.3 (rank 1 of 9, +0.1 over TinierHAR, a tie), +0.9 over MicroHAR (13 of 16), +1.3 over
  LW-Light (12). On all three Pareto fronts. Lowest peak RAM and flash of all neural models on all 16 datasets,
  latency 1.17-1.32x MicroHAR (max 599 ms, UMAFall). Only MicroHAR and MicroHAR-Full fit and meet the budget everywhere.
- Text: abstract (now 186 words), introduction (claims and contribution 2), 4.3 (variant paragraph with the
  parameters-vs-flash explanation), 6.1 and 6.3, 7 intro and 7.5 (pointer to the variant), 8 (intro, model choice),
  appendix tables. "Fastest neural model with the least peak RAM" became "fastest neural model, less peak RAM than
  every baseline".
- Pending: PTQ of MicroHAR-Full (the 16 datasets are no longer on the SSD; `mcu/ptq/run.py` re-downloads them).
  Until then its int8 cells are "--" and the PTQ caption carries a TODO.
- Activity figure (paper Fig. 8) now shows MicroHAR-Full too. `paper_activity.py` recovers each csv row's class
  index by matching its stored MicroHAR F1 to the runs (all 197 rows unique to 1e-6), since the class-name cache is
  gone, and now writes `index`, `full`, `delta_full`. MicroHAR-Full minus LW-Light per class: static -1.0 (MicroHAR
  -1.4), periodic +1.5 (+0.1, better on 55 of 89), transitions +6.4 (+6.5), falls +0.9 (+0.4). Its broad gain over
  MicroHAR comes from periodic activities.
- Fig. 8 replaced by a dot plot of every model's mean per-class F1 per group (panel per group, own scale;
  `figures/activity_models.csv`, keys `act/model/<model>/<group>`, `act/best/<group>`). Static: forest 90.5 best,
  LW-Light 88.3, MicroHAR-Full 87.2, MicroHAR 86.9. Periodic: MicroHAR-Full 84.8 best, TinierHAR 84.3. Postural
  transitions: CNN-HAR and TinierHAR 64.9, TinyHAR 64.2, MicroHAR 64.0, MicroHAR-Full 63.9, but LW-Light 57.5 and
  LITEWAY 50.0. Falls: CNN-HAR 51.2 best, forest 50.3, MicroHAR-Full 48.7, MLP-HAR 42.1.
- Fig. 8 variance: whiskers are +-1 SD over seeds of each group mean (0.2-1.9 points). Spread over classes (IQR
  15-20 points, 95% CI of the mean +-4-8) is shared by all models on the same classes, so boxplots would hide
  paired differences such as MicroHAR's +6.5 on postural transitions (better on 16 of 16 classes).
- Views ablation split like Fig. 8 (keys abl/<variant>/transition, /fall): short only static -0.6, periodic -1.3,
  transitions -2.5, falls -4.1; long only -0.1, -0.6, -2.0, -0.8. Falls depend mostly on the long view, postural
  transitions on both. Other variants: full mixing transitions 0.0, falls +0.6; r = 8 -1.9 / -1.4; attention
  -0.6 / -0.8; mean pooling 0.0 / -1.5; ReLU -0.2 / -0.4. Paper 7.1 updated.

### 14.11 PTQ of MicroHAR-Full (2026-11-28, 16 datasets x 3 seeds, all folds; float reproduces every run)

Int8 macro-F1 79.1 (float 80.3, drop -1.2; MicroHAR -2.0, LW-Light -3.8, TinierHAR -4.3), agreement 0.957. The
most accurate int8 model of the 7 whose int8 model runs on every dataset (CNN-HAR 78.5 next), +3.8 over LW-Light's
int8 and better on 14 of 16. Paper: 6.1 one sentence, PTQ table filled, caption TODO removed; keys ptq/full/...
(`paper_results.py`: ptq/full/minus/lw, /better/lw/n, /rank, /pool/n). The run hung once when the exFAT SSD stopped
responding (process in disk wait, `diskutil` hung) and resumed after a restart; SAD's download then failed once
(whar-datasets issue 4) and succeeded on rerun.

### 14.12 Ablations retrained at r = 4 on the 7 wide datasets (2026-11-29)

105 runs (short only, long only, ReLU Stem 1, mean pooling, attention pooling; 7 datasets x 3 seeds) and 35 TFLM
deployments. Every ablation now compares with MicroHAR itself; the r = 8 caveat is gone from Sec. 7.
Over 16 datasets: short only -1.03 (median -1.12, 5/11), long only -0.53 (-0.37, 6/10), ReLU +0.17 (-0.11, 7/9,
-0.09 w/o w-HAR), mean pooling +0.47 (+0.23, 10/6, +0.10 w/o w-HAR), attention +0.58 (+0.29, 10/6, +0.30 w/o
w-HAR). The pooling gains grew mainly because MicroHAR itself is lower on MHEALTH at r = 4; all per-dataset gains
are within seed spread, and both lose on UMAFall (-2.2, -3.7) and on falls and transitions. Verdict unchanged
(keep max), text now says "less than MicroHAR's spread across seeds" instead of "only through w-HAR".
Board: attention 1.04x latency, 1.06x RAM, 1.10x flash; short only 0.69x / 0.79x; long only 0.95x / 0.94x.

### 14.13 Pilot: full mixing + ReLU after Stem 1 + long-view attention (2026-11-30, 16 datasets x 3 seeds)

`micro-har+full_mix=true,stem1_linear=false,view_pool=attention`, tested as a possible new default (would need 261
more runs for its ablations). Mean macro-F1 81.0 (MicroHAR-Full 80.3, MicroHAR 79.4).
- vs MicroHAR-Full: mean +0.69, median +0.30, **+0.10 without w-HAR**, 10/6, beyond 1.0 point 5/2.
  w-HAR +9.7 (seed SD 5.1) carries the mean. Losses UMAFall -2.9, UP-Fall -1.0, PAMAP2 -1.0, MHEALTH -0.7.
  Per class: periodic +0.7, static +0.5, transitions +0.1, falls -0.5.
- vs MicroHAR: +1.64 mean, 15/1 (UMAFall -2.7 the only loss).
Verdict: fails the adoption rule against MicroHAR-Full (gain within seed spread outside w-HAR, loses on falls),
and attention costs extra on the board. Keep the two-variant paper; no board/PTQ needed unless used as a row.

### 14.14 Paper reframed: MicroHAR = full mixing + ReLU after Stem 1, MicroHAR-Fast = separable (2026-11-30)

Decision (user): the full-mixing model becomes MicroHAR, the depthwise-separable one MicroHAR-Fast. ReLU after
Stem 1 goes into both architectures without an ablation (ReLU cost 1.00x on the board and +0.2 / -0.1 w/o w-HAR on
the separable model, so linear and ReLU are equivalent and ReLU needs no justification). Mean pooling and the ReLU
rows are dropped from Table 5. Specs: MicroHAR `micro-har+full_mix=true,stem1_linear=false`, MicroHAR-Fast
`micro-har+stem1_linear=false` (runs and board done, PTQ missing).
- `scripts/paper_models.py` resolves each variant to its ReLU spec once runs, board and PTQ are complete, else to the
  linear-stem stand-in (`micro-har+full_mix=true`, `micro-har`); all generators print which. Keys keep their tags
  (mh = MicroHAR-Fast, full = MicroHAR); summary table, Pareto and PTQ table now use MicroHAR as reference.
- `paper_ablation.py`: rows short, long, attention move to MicroHAR when `<MAIN>+option` runs are complete, else stay on
  the Fast stand-in (key `abl/<tag>/base`); mixing row = MicroHAR-Fast vs MicroHAR; r = 8 stays on Fast.
- `paper_arch.py`: per-block table (Table 2) is the full-mixing MicroHAR with ReLU; `arch/ex/fast/...` for Fast.
- Pending runs (user, 144): MicroHAR and its two view ablations. Then: board deployments of the new specs
  (MicroHAR, both view ablations, pilot = attention row), peak_tensors rows, PTQ of both variants, regenerate all five
  generators. `run_paper_datasets.py` now keeps datasets by default (`--delete-datasets` to remove).

### 14.15 MicroHAR (full mixing) operators measured on the board: cost-model validation (2026-11-30)

`uv run python mcu/gen_ops.py --set full`: MicroHAR with full mixing convolutions as `latency.micro_har_ops(...,
full_mix=True)` lists it (ReLU after Stem 1 is fused, no extra operator), 16 datasets, 180 operators, plus 44
operators of the separable MicroHAR on WISDM, UCI-HAR and PAMAP2 as a drift control (`microhar_ctrl`), 9 runs each,
no errors. Raw: `mcu/results/nrf5340_cmsisnn_full.csv`. Control against the 2026-11-17 run: total +0.4 %, median
op +1.5 %, so no drift worth correcting (the "core clock about 0 MHz" line is the known DWT/WFI artifact).
- Whole-model error of the cost model: -11.3 to -4.7 % (underestimates on every dataset). Overall median error over
  all 70 held-out model-dataset pairs rises from 4.7 to 7.6 %, per-operator median from 3.9 to 4.3 %.
- Source: Stem 1 (DW mult 4) predicted 0.71x of measured and 22 % of MicroHAR's kernel time (same operator as in
  MicroHAR-Fast, findings 8.4), the full k x 1 convolutions 0.93-0.95x.
- Paper: Fig. 3b shows MicroHAR, Sec. 3.3 says "both MicroHAR variants" and "at most 11.3 % for MicroHAR", appendix
  C reports the range and the full-convolution underestimate.

### 14.16 Cost model: own coefficients for depthwise with multiplier and a kernel along time (Stem 1) (2026-11-30)

Stem 1 (DW, multiplier 4, k5 x 1, stride 2, one input map per channel) was predicted 0.71x of measured. The grid's
six shapes of this kind (all at 150 steps) were already 0.75-0.85x, because the `DW mult4k` fit was dominated by the
fusion-like 1 x W kernels. One coefficient set cannot fit both (max error 42 % after adding data); split, both fit.
Mechanism: `arm_depthwise_conv_s8` loops over kernel rows outside and columns inside, so a kernel along time pays the
outer-loop overhead on every tap (10.5 vs 3.8 cycles/MAC fitted, 33 vs 9.9 measured cycles/MAC median).
- New grid `gen_ops.py --set stemgrid`: 97 shapes (mult 4 with k 3/5, s 1/2; mult 8 with k5 s2; h 60-600;
  c 3-48), `mcu/results/nrf5340_cmsisnn_stemgrid.csv`. Fitted together with the grid (`fit_latency.py` reads both);
  new kernel `DW mult4k time` (latency.Op.kernel: mult % 4 == 0, kw == 1, kh > 1). The held-out model operators
  (micro, full, baselines) stay out of the fit.
- Held-out validation: median whole-model error 7.6 -> 3.9 % (70 pairs); MicroHAR -11.3..-4.7 -> -5.3..-1.9 %,
  MicroHAR-Fast -8.9..-1.4 -> -3.2..+1.8 %, LITEWAY-Light (deployment layout) -6.8..+0.8 -> -7.8..-0.5 %;
  Stem 1 28 % -> 4 % too low. Estimates in the paper moved slightly (running example MicroHAR 15.6 -> 16.3 ms,
  ratio to LITEWAY-Light 0.47 -> 0.49; MicroHAR-Fast 0.40 -> 0.43).
- paper_mcu.py: removed the stale "underestimates everywhere" guard; kernel table and Fig. 3a get the new row.

## 15. Paper restructuring and cost-model checks (2026-12-01)

- Paper presents MicroHAR (full mixing) only; MicroHAR-Fast is "the separable variant", in Sec. 7.2 and appendix
  measurements only. Figures/tables use SHOWN order (paper_results.py).
- Held-out validation without the separable variant: 54 pairs, 994 operators, median whole-model error 4.5 %
  (op 4.5 %). MACs-only baseline (one cycles/MAC, geometric mean fitted on the held-out models themselves,
  14.8 cyc/MAC): median 46 %, max 327 %; overestimates MicroHAR and CNN-HAR, underestimates LITEWAY-Light.
- MAC ranking of deployed neural models (TFLM latency, per dataset): mean Spearman 0.91 (0.60-1.00, 16 datasets,
  3-7 models); 21 of 227 same-dataset pairs misordered, 12 of them MicroHAR vs LITEWAY-Light.
- Strides: the cost model estimates every extra stride as cheaper (e.g. W-HAR 4 -> 5 strides 55.2 -> 51.1 ms,
  UMAFall 232.4 -> 217.5, PAMAP2 155.0 -> 146.6). The old MAX_STRIDES reason ("a fifth would exceed LITEWAY-Light")
  does not hold; the cap only binds on W-HAR and UMAFall. Paper now justifies strides by the ~19-step target only.
  Open: a fifth-stride run on W-HAR and UMAFall would show whether the cap matters for F1.

## 16. Final MicroHAR (ReLU after Stem 1) in the paper (2026-12-02)

All runs, board deployments (tflm_results/main) and PTQ rows of `micro-har+full_mix=true,stem1_linear=false` and
`micro-har+stem1_linear=false` exist, so paper_models no longer falls back to the linear-stem stand-ins; the
ablations (short, long, attention) are now on MicroHAR itself (r = 8 stays on the separable stand-in).

- Mean macro-F1: MicroHAR 80.32 -> 80.56 (gain mostly w-HAR +4.6; other datasets 8 up / 8 down, -1.6..+1.1),
  separable 79.38 -> 79.55. TinierHAR 80.26, LITEWAY-Light 79.01. MicroHAR is now rank 1 (+0.3 over TinierHAR,
  within seed sd 1.5). Paper: "matches ... (both 80.3 %)" -> "slightly higher macro-F1 than TinierHAR (80.6 vs 80.3)".
- Int8 drop: MicroHAR 1.51, CNN-HAR 1.51 (tie), separable 2.6. Paper: "as much as CNN-HAR".
- Ablations (delta, w/o w-HAR, W/L; MACs, latency ratio): short view only -1.7 (-1.7) 2/14, 0.49, 0.63; long view
  only -0.8 (-0.8) 6/10, 0.98, 0.96; separable mixing -1.0 (-1.1) 5/11, 0.46, 0.79; attention pooling +0.5 (+0.2)
  10/6, 1.00, 1.04. Verdict unchanged: keep two views and full mixing, reject attention (below seed spread).
- Views by activity: short only: transitions -2.6, falls -2.9, periodic -2.1, static -0.6; long only: transitions
  -0.9, falls -2.5, periodic -0.4, static -0.2. Falls need both views, transitions mostly the long view.
- Per class vs LITEWAY-Light: transitions +6.2, periodic +1.7 (53/89), falls +0.7, static -0.5.
- Ablation table now reports MACs instead of params (count_macs in paper_ablation.py, matches cost.micro_har).
- Gotcha: paper_activity.py needs --datasets-dir for class names; without it the activity groups silently shrink
  (89 -> 9 periodic classes), and paper_ablation.py, which reads figures/activity.csv, must run after it.
  peak_tensors.py must be rerun before paper_scaling.py.
- Table 4 (summary, 2026-12-02): dropped the fit-subset Delta F1 column; Int8 is now absolute int8 macro-F1 over
  every dataset where the int8 model runs (superscript n if not 16), like F1. Reason: CNN-HAR showed F1 80.0 (< MicroHAR)
  next to Delta F1 +1.0 (its 8 fitting datasets), which read as a contradiction. The fit-subset comparison stays in
  Fig. 7 (Pareto) and Sec. 6.3.
- Memory layout on the final MicroHAR (2026-12-02): direct export (`micro-har-direct+full_mix=true,stem1_linear=false`,
  export_case.py now accepts options) deployed on WISDM, HAPT, UCI-HAR, PAMAP2. Without the layout: latency x1.33
  (1.16 PAMAP2 .. 1.45 HAPT), RAM x0.98, flash x1.00 (0.95 on PAMAP2, where the layout repeats depthwise weights
  for 52 channels). Cost-model estimate was 1.24-1.33, so it agrees. Separable variant gains more (1.33-1.66).
  Table 5 has a new "Deployment" group with this row.
- Direct export extended to all 16 datasets (2026-12-02): latency x1.29 (1.16-1.45), RAM x0.97 (0.86-1.00),
  flash x0.99 (0.93-1.02). All run within the window. Table 5 and Sec. 7 use the 16-dataset numbers.

- 2026-12-02 appendix restructure: A protocol (+PTQ), B board measurements (operators, kernels, validation table
  tab:validation without separable variant so its 54 pairs match the MAC-count row, deployments, arena), C per-dataset
  (tab:ptq now bold best FP32 + mean FP32 + mean seed SD row, replaces tab:results; new tab:ablation-datasets from
  paper_ablation.py with per-dataset dF1 per variant and direct-export latency ratio), D scaling. Dropped the
  separable-variant latency-levels section except the interpreter-overhead sentence. Appendix ends with \clearpage,
  otherwise acmart drops the last single-column float.
- 2026-12-02: dropped Fig. scaling (appendix) and variables-scaling.tex; estimate-only, deployment table shows the same ordering measured. paper_scaling.py no longer needed for the paper.
- 2026-12-02 TFLite operator check (mcu/tflm/compare_ops.py, results/tflite_ops_check.json, HARena litert venv):
  MicroHAR (full_mix, stem1 ReLU) export matches latency.micro_har_ops exactly in op kinds and MACs on all 16
  datasets; export-only ops: 3 QUANTIZE, 4 RESHAPE, 1-3 PAD, 1 CONCATENATION, 1 DEQUANTIZE. LITEWAY-Light as released
  and CNN-HAR: MACs equal, but ELU decomposed (EXP/SUB/GREATER_EQUAL/SELECT_V2), CUSTOM ops, 6-8 TRANSPOSE, CNN-HAR LRN
  as 20 SLICE + 20 ADD + 12 MUL + 4 DIV; their op lists are lower bounds on operator count. Paper TODO resolved.
- 2026-12-02 tables/deployment.tex: random-forest columns added (nrf5340_forest.csv, not bolded, as in Tab. 4).
- 2026-12-02: ablation W/L counted on deltas rounded to 0.1 (r = 8 now 3/3; PAMAP2 +0.0x is a tie), so Tab. 5 matches Tab. 10.
- 2026-12-02: appendix ablation tables split: tab:ablation-datasets (F1 + dF1 only) and new tab:ablation-latency (per-dataset latency ratio of every variant incl. direct export), both from paper_ablation.py.
- 2026-12-02: per-dataset ablation tables merged into one table* (tab:ablation-datasets): per variant dF1, latency, RAM, flash ratios; direct export lat/RAM/flash. tab:ablation-latency removed. MACs per dataset not shown (analytic).
- 2026-12-02: appendix tab:activity-groups (scripts/paper_activity_groups.py from figures/activity.csv): class names per group per dataset; counts 34/89/16/16 + 42 not grouped match act/*/n. Baselines sentence in A.2: architecture-internal hyperparameters as original implementations (as in HARENA).
- 2026-12-03: r = 8 ablation rerun on MicroHAR itself (`micro-har+full_mix=true,stem1_linear=false,virtual_sensors=8`,
  7 wide datasets x 3 seeds, all deployed and within the window). Against MicroHAR: params x1.63, MACs x1.05, latency
  x1.06 (1.04-1.08), RAM x1.02, flash x1.02, dF1 -0.2 mean / -0.4 median, W/L 3/4 (best MotionSense +0.7, worst
  MHEALTH -1.3); per class static +0.1, periodic -0.2, transitions -0.5 (3 classes), falls -0.8 (8 classes).
  Verdict: r = 4 stays. On the separable stand-in it was +0.2 / 0.0, 3/3, so the conclusion is unchanged. No ablation
  uses the stand-in any more; Sec. 7 comment and the tab:ablation-datasets caption updated.

## 17. Checks for the paper feedback (2026-12-03, full analysis in NanoHAR/feedback/analysis.md)

One-off scripts over existing results: `scripts/feedback_stats.py`, `mcu/feedback_layout.py` (run from the repo root).
- Layout asymmetry: on the board only MicroHAR uses the folded layout, LITEWAY-Light is deployed as released. LITEWAY-Light /
  MicroHAR latency: 3.16x as in the paper, 2.45x (2.20-2.84) with MicroHAR's direct export; kernels only (15 datasets)
  2.60x as released, 2.02x (1.88-2.32) with both folded. Folding speeds up LITEWAY-Light's kernels 1.29x. Verdict: claim
  holds, must be disclosed. Open: folded LITEWAY-Light deployment on the board.
- Wilcoxon over 16 datasets, Holm: FP32 better than LITEWAY-Light (p 0.026), LITEWAY (0.016), MLP-HAR (0.001); n.s. against
  TinierHAR (0.50), CNN-HAR (0.39), TinyHAR (0.20), forest (0.09). Int8: LITEWAY-Light 0.001, CNN-HAR 0.33, forest 0.09.
- Hop: at 3 s LITEWAY-Light also meets the budget on 16/16; MicroHAR is the only neural model from 0.6 to 1.9 s.
- Int8 lead on fitting datasets: LITEWAY-Light +3.8, TinierHAR +3.3 (11), CNN-HAR -2.2 (8; FP32 -1.05).
- "About 19 steps remain" is wrong on 5 datasets: WISDM and UP-Fall 8, DSADS 10, UMAFall 38, w-HAR 47.
- Feedback worked into the paper (branch `feedback` of NanoHAR, 10pt). `paper_results.py` now writes the numbers: `gmfull/lw/latency/direct`
  (2.45, neither model in the folded layout), `ptq/fit/<tag>/{n,delta,float}` (int8 lead where the baseline fits), and
  `sig/...` (Wilcoxon with Holm, FP32). Regenerated `variables.tex` differs from the old one only by these keys.

## 18. Which baselines the folded layout applies to (2026-12-04)

Question: can the paper say "where applicable, the baselines also use the memory layout"? Checked the deployed int8
exports (`mcu/tflm_results/main/artifacts/<model>/<dataset>/window_3s/model.tflite`, UCI-HAR and PAMAP2) for depthwise
convolutions that slide over time and run per sensor channel (input width = C > 1, kernel width 1). Only these fold.

| Model | Foldable DW layers | Share of MACs (UCI-HAR / PAMAP2) |
|---|---|---|
| LITEWAY-Light | 8 (whole encoder) | 36 % / 36 % |
| LITEWAY | 8 (whole encoder) | 37 % / 37 % |
| TinierHAR | 8 (encoder, same layer list as LITEWAY-Light) | 16 % / 18 % |
| TinyHAR | 1 (first layer, multiplier 32) | 2 % / 2 % |
| CNN-HAR | 1 (first layer, multiplier 50) | 4 % / 3 % |
| MLP-HAR | 0 | 0 % |

Depthwise layers cost several times more cycles per MAC than convolutions (Sec. 3), so their share of the latency is
larger than of the MACs. Verdict: the sentence is **not** true yet. No baseline runs folded on the board. The layout
applies to LITEWAY-Light, LITEWAY, and the encoder of TinierHAR; for TinyHAR and CNN-HAR only to the first layer, and
MLP-HAR has no such layer. To claim it, fold and remeasure the first three (TODOs.md in NanoHAR). Script: one-off,
flatbuffer read with HARena's litert venv.

### 18.1 Folded exports of the baselines (2026-12-04)

- `mcu/tflm/fold.py`: generic module swap, model names `<baseline>-fold` in `export_case.py`. Finds every Conv2d with
  kernel width 1 and groups = input maps whose input is (B, c, t, D) on the example window, folds a BatchNorm that
  directly consumes it (fx graph, or the next module of an nn.Sequential when fx cannot trace), and runs it on the
  folded view with repeated weights. Whole blocks of per-channel layers (folded convs, BN, activations, pooling over
  time) run folded end to end, so their activations and residual ADDs do not sit between transposes.
  `fold_model` asserts the same outputs (rtol 1e-4); `fuse_reshapes.py` checks bit-identical TFLite outputs.
- `fuse_reshapes.py`: second pass for branching layout chains (a folded tensor feeding two layers). MicroHAR's export
  is byte-identical with the old and new pass (UCI-HAR, checked).
- Host exports, UCI-HAR (TRANSPOSE count original -> folded): LITEWAY-Light 7 -> 8 (the extra one is the real reorder
  before its GRU), TinierHAR 1 -> 1, TinyHAR 2 -> 2, LITEWAY 6 -> 20 (its SE block averages over all channels between
  each depthwise conv and its BN, so these blocks cannot run folded), CNN-HAR 8 -> 11 (pooling between the folded
  first layer and the cross-map LRN). Exports and fusion pass also for T300/D52 (PAMAP2) and T600/D39 (UMAFall).
- Rule for the paper: every baseline with foldable layers is exported folded and measured; the folded export is kept
  where it lowers the latency on the board (expected for LITEWAY-Light, TinierHAR; to be seen for LITEWAY, CNN-HAR).
  MLP-HAR has no foldable layer.
- Board results (nRF5340, `mcu/tflm/run.py --out main`, all 16 datasets). Geometric mean of folded / released over the
  datasets where both fit:

  | Model | Latency | Peak RAM | Flash | Fits | Verdict |
  |---|---|---|---|---|---|
  | LITEWAY-Light | 0.84 | 1.11 | 1.13 | 16/16 | folded (UCI-HAR 110.0 vs 130.7 ms, UMAFall 1571.7 vs 1966.5 ms, still late) |
  | LITEWAY | 0.93 | 1.22 | 1.16 | 16/16 | folded, now late on UMAFall and PAMAP2 only (was also SAD) |
  | TinierHAR | 0.87 | 1.05 | 1.07 | 12/16 | folded, same 4 datasets do not fit |
  | TinyHAR | 1.00 | 1.02 | 1.03 | 12/16 | folded (0.998, one layer only, kept for the uniform rule) |
  | CNN-HAR | 1.03 | | | 8/16 | slower, stays as released |

  Folded LITEWAY-Light runs 60 to 61 operators against 54 to 55 as released (`compare_ops.py`), but is faster.
- Effect on the paper (`paper_results.py` `FOLDED`, `paper_mcu.py`): MicroHAR vs LITEWAY-Light latency 3.16x -> 2.65x
  (`gmfull/lw/latency`, the released one stays as `gmfull/lw/latency/released`), peak RAM 2.95x -> 3.26x, flash
  1.29x -> 1.46x. TinierHAR 7.22x -> 6.26x latency. MicroHAR still has the lowest latency, RAM and flash of all
  neural models on all 16 datasets (next model: 2.92x to 3.96x latency). Neither folded stays 2.45x.
  Kept on the released export: the LITEWAY-Light profile (Sec. 3), kernel-overhead ratios and the HARENA HAPT check.
- Verdict: the paper now says every baseline with per-channel temporal convolutions is exported in the layout and
  kept where it lowers latency (Sec. 5.3, 6.2, A.4). The layout explains only part of the gap, the architecture the rest.
