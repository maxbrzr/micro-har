# Next NanoHAR base architecture and ablation plan

Status (2026-11-17, evening): implemented as its own model, **MicroHAR** (`micro-har`, `src/micro_har/micro_har.py`),
so NanoHAR stays unchanged. MicroHAR = NanoHAR with `residual=false`, `stem1_linear=true` and the new
`fusion_rule=pow2`: r = 2 below 4 channels, 4 below 16, 8 from 16 on (replaces the sqrt rule and its cap). Ablations
as `micro-har+relu_mid=true`. First run: all 16 datasets, 3 seeds (commands in section 4).

Per dataset (latency model, nRF5340): latency 0.35-0.47x LITEWAY-Light, params 0.45-0.84x, except UTD-MHAD
(27 classes, r 3 -> 4): 1.05x LW's params, the one dataset where MicroHAR is larger.

Earlier status: ablation 1 screened on UTD-MHAD, HAPT, USC-HAD (findings.md 4.9): the linear stem 1 without
shortcuts is level with NanoHAR (+0.38 points on average) at 0.44x LITEWAY-Light's latency. Next: all 16 datasets.
Earlier status: proposal. It follows from the on-device latency measurements
([findings.md](findings.md), section 8) and the F1 evidence of sections 4 and 6. The cost numbers below come from
`micro_har.cost` (params, MACs) and `micro_har.latency` (estimated nRF5340 latency, Cortex-M33 with CMSIS-NN at 128
MHz, deployment layout). Shapes and receptive fields are checked against the PyTorch model.

## 1. Architecture

Changes against the current default with the softer cap (C48):

1. No stem shortcuts (`residual=false`). They cost about 40 % of the latency (two 1x1 projections and two adds over
   the largest tensors).
2. Linear stem 1 (`stem1_linear=true`): no ReLU after stem 1, so signed values reach stem 2 without a shortcut.
   This is what the shortcuts provided.
3. r = 2 below 4 channels, 4 below 16, 8 from 16 on (`fusion_rule=pow2`). CMSIS-NN runs a depthwise conv with
   multiplier 4 or 8 on its fast path, and other multipliers (3, 6) on a scalar fallback. On 3 channels r = 2 stays:
   r = 4 would save 0.1-0.2 ms for 40-60 % more params.

Everything else stays: per-axis encoder with shared weights, T/4 processing before the third stride, two views,
per-map fusion with shared weights and separate BN per view, max over time, linear classifier.

### Data flow (UCI-HAR: 150 steps x 9 axes, 6 classes)

Shapes in PyTorch layout (maps, time, axes). On the microcontroller the same memory is NHWC (time, axes, maps).

```
input                    (1, 150, 9)      the window as a one-map image: time x sensor axes
  |
stem 1                   (4,  75, 9)      regular conv k5, stride 2, 1 -> 4 maps, BN, linear (no ReLU)
  |                                         per axis, shared weights (20 weights)
stem 2                   (4,  38, 9)      depthwise k5, stride 2 (one filter per map)
                         (8,  38, 9)      1x1 conv 4 -> 8 maps, BN, ReLU (first nonlinearity)
  |
mixing block, stride 2   (8,  19, 9)      depthwise k5 /2, 1x1 8 -> 8, BN, ReLU
  |------------------------------------> short view source
  |
2 mixing blocks          (8,  19, 9)      depthwise k5, 1x1 8 -> 8, BN, ReLU (twice, no stride)
  |------------------------------------> long view source
  |
fusion (each view)       (32, 19, 1)      1 x 9 conv, groups = 8: each map forms r = 4 combinations of the 9 axes
                                            same weights for both views, separate BN
max over time (each)     32               concatenated: 64 features
dropout, linear          64 -> 6
```

At 100 Hz and above (4 strides) a second strided mixing block follows the first, at T/16. With 18 or more channels
r = 8, so fusion gives 64 channels per view and the classifier sees 128 features.

### Which blocks are depthwise-separable

| block | type | why |
|---|---|---|
| stem 1 | regular conv, 1 -> 4 maps | one input map: a depthwise-separable conv would give 4 scaled copies of one filter |
| stem 2 | depthwise k5 + 1x1 4 -> 8 | per-map temporal filter, then map mixing |
| mixing blocks | depthwise k5 + 1x1 8 -> 8 | same |
| fusion | grouped 1 x D conv (groups = maps) | per map, its own combinations of the sensor axes |

No block has a shortcut. Before this change the two stems had 1x1 projection shortcuts; the mixing blocks never had
any (`mix_residual` is an ablation, off by default).

### Receptive fields

Each layer adds (kernel - 1) x the stride accumulated before it.

| stage | cumulative stride | receptive field (samples) | at 50 Hz |
|---|---|---|---|
| stem 1 | 2 | 5 | 0.1 s |
| stem 2 | 4 | 13 | 0.26 s |
| strided block (short view) | 8 | 29 | 0.58 s |
| extra block 1 | 8 | 61 | 1.2 s |
| extra block 2 (long view) | 8 | 93 | 1.86 s |

At 100 Hz with 4 strides: 61 and 189 samples, again 0.6 s and 1.9 s; the stride rule keeps receptive fields
constant in seconds. Each feature sees one section of the 3 s window (a step, an arm movement); the max over time
then searches all positions of the window. Removing the shortcuts does not change the receptive fields (they were
1x1).

### Deployment layout

- Stem 1 runs as a depthwise conv with channel multiplier 4 over the axes: (150, 1, 9) -> (75, 1, 36), the same
  memory as (75, 9, 4).
- Every depthwise conv runs on the (t, 1, axes x maps) view of the same memory, weights tiled per axis.
- Pooling uses `MAX_POOL_2D` over the whole time axis instead of `REDUCE_MAX`.
- BN folds into the convs, ReLU fuses into them. Nothing else is needed: no add, no transpose.

### Estimated cost

| | params | MACs | latency (est.) |
|---|---|---|---|
| UCI-HAR, LITEWAY-Light | 2,037 | 196k | 33.4 ms |
| UCI-HAR, C48 (current) | 1,098 | 110k | 22.8 ms |
| UCI-HAR, proposed base | 1,062 | 96k | **13.4 ms** |
| PAMAP2, LITEWAY-Light | 9,492 | 2,213k | 351 ms |
| PAMAP2, C48 (current) | 4,281 | 1,125k | 242 ms |
| PAMAP2, proposed base | 5,493 | 1,001k | **125 ms** |

Over the 16 datasets relative to LITEWAY-Light: latency 0.41x (0.35-0.47; C48: 0.72x), MACs 0.49x (C48: 0.55x),
params 0.65x (0.45-0.83; C48: 0.60x). Params rise on many channels because r = 8 instead of 6.

Where the time goes (UCI-HAR, 13.4 ms): stem 1 2.5 ms, stem 2 2.9 ms, per-axis mixing blocks 6.6 ms, fusion 1.3 ms, pooling
and classifier 0.1 ms.

## 2. Risk

The F1 effect of removing the shortcuts. Variant A (no shortcuts, ReLU after stem 1) lost 0.63 points on average
and about 1 point on 8 of 9 few-channel datasets (findings.md, 4.8), which put it below LITEWAY-Light. The linear
stem 1 is meant to recover that. If it does not, ablation 1 shows which cheaper alternative does.

## 3. Ablation plan

One change at a time against the base. Screening: 5-6 datasets, 3 seeds (single seeds mislead at effects of about
1 point). Winners then run on all 16 datasets. UCI-HAR alone is not a guard (it hid the shortcut loss).

| # | question | variants | datasets | latency effect | status |
|---|---|---|---|---|---|
| 1 | how to replace the shortcuts | linear stem 1 (base); LeakyReLU stems; relu_mid; stem 2 shortcut only; stem 1 shortcut only; both (= C48) | UTD-MHAD, USC-HAD, WISDM, UniMiB-SHAR, HAPT (where A lost most) | 0.41x to 0.72x of LW | command ready |
| 2 | r a multiple of 4 | r = 8 vs r = 6 | MHEALTH, HuGaDB, UMAFall, UP-Fall, DSADS, PAMAP2 | -5 to -10 % | needs a rule option |
| 3 | relu_mid in the mixing blocks | on / off | 5 mixed | 0 | implemented |
| 4 | patch stem | stems 1 + 2 replaced by a fully connected layer on 4-sample patches per axis (4 -> 8 maps, T/4) | 5 mixed | stems from about 7 ms to about 1 ms (UCI-HAR) | needs code |
| 5 | earlier fusion | fuse after the strided block; the extra blocks run on r virtual sensors instead of D axes | the 6 many-channel datasets | up to 6x cheaper blocks there | needs code |
| 6 | short view needed | both views / long view only | 5 mixed | -3 to -7 % | implemented (`multi_scale=false` changes more; needs a precise option) |
| 7 | dropout rate and site | 0.1 / 0.3 / 0.5, fusion vs pooled | 5 mixed | 0 | implemented |

Order: 1 and 2 settle the base (small, low risk). Then 4 and 5, the structural steps, which need new options and
only make sense on a settled base. 6 and 7 last.

Ablation 1 (75 runs, download-train-delete):

```bash
caffeinate -is uv run python scripts/run_paper_datasets.py --seeds 0 1 2 --only utd_mhad usc_had wisdm unimib_shar hapt --models "nano-har+residual=false,stem1_linear=true" "nano-har+residual=false,stem_act=leaky" "nano-har+stem_shortcuts=stem2" "nano-har+stem_shortcuts=stem1" "nano-har+relu_mid=true,residual=false" 2>&1 | tee shortcuts.log
```

The C48 reference on these five datasets is plain `nano-har` (the cap does not bind below 23 channels).

Success criterion for ablation 1: a variant without shortcuts within about 0.3 points of NanoHAR on these five
datasets. Falling back to one shortcut still saves about 20 % latency.

## 4. First MicroHAR run (all 16 datasets, 3 seeds)

Three terminals, balanced to about 62 min per seed each (about 3 h in total, plus downloads). Datasets go to the
SSD and are kept. Logs in `logs/`. Finished runs are skipped on a restart.

```bash
caffeinate -is uv run python scripts/run_paper_datasets.py --keep --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" --seeds 0 1 2 --only uma_fall wisdm w_har utd_mhad mhealth --models micro-har 2>&1 | tee logs/micro_1.log
```

```bash
caffeinate -is uv run python scripts/run_paper_datasets.py --keep --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" --seeds 0 1 2 --only dsads pamap2 hugadb uci_har daphnet --models micro-har 2>&1 | tee logs/micro_2.log
```

```bash
caffeinate -is uv run python scripts/run_paper_datasets.py --keep --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" --seeds 0 1 2 --only usc_had unimib_shar hapt motion_sense uca_ehar up_fall --models micro-har 2>&1 | tee logs/micro_3.log
```

Comparison per dataset: `micro-har-eval --dataset X --seeds 0,1,2 --models nano-har micro-har liteway-light` (and
`nano-har+max_fused=48` where it binds). MHEALTH: the SSD copy has other subject ids than the original NanoHAR and
LW runs, so only the C48 runs pair with it.
