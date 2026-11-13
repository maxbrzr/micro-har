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

## 5. Memory

- Peak activation memory is at stem 2 (input 2TC + output 2TC elements, about 4-6 TC bytes at int8), identical to LW
  (same stems): 5.4 KB (150 x 9), 62 KB (PAMAP2), 94 KB (UMAFall).
- The encoder never mixes channels and fusion is linear over channels, so the MCU could run the encoder per channel
  and accumulate fusion: peak about C times smaller (PAMAP2 ~60 KB -> ~3 KB). Not implemented.

## 6. Open

- Overfitting losers (UCA-EHAR, Daphnet, MHEALTH, HuGaDB, DSADS): untested. Candidates: `sensor_dropout=0.1`,
  `dropout=0.5`, `n_mix=2`, `view_pool=mixed` (dropout bias may matter there).
- UP-Fall: underfits, but not from resolution. Possibly its 42 mixed channels (lux, EEG, infrared) or 60-step windows.
- HuGaDB: bicycling and sitting in car come from one subject, so both models score 0 (data issue).
- UTD-MHAD: NanoHAR stops at the 150-epoch cap in 62 % of folds.
- Any winner needs HAPT and UniMiB-SHAR as guards, then 3 seeds on all 16 datasets.
