# TODO

All 16 datasets × 2 models × 3 seeds are complete. `scripts/run_paper_datasets.py` reruns only missing runs.

## After new runs

Regenerate the paper's results figure, table, CSV, and variables.tex:

```bash
uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
```

Then reread the dataset-specific sentences in Section 6.1 and 6.2 (marked with a check comment).

`micro-har` is complete on all 16 datasets and Section 6.1, the intro, and the abstract use it (findings 9.1).
`liteway-light` on mhealth was rerun on the current download (findings 9.1), old runs in `runs_old/`.
Stopped 2026-11-18: `micro-har+fine_blocks=1` screen (interim in findings 9.3, w-HAR and MotionSense never ran).
Running: `micro-har+head_hidden=16` screen on UCI-HAR, HuGaDB, UP-Fall, DSADS, PAMAP2, MotionSense (findings 9.4).
Architecture numbers (Section 4) come from `uv run python scripts/paper_arch.py --paper-dir ../NanoHAR`.

## Later: dropout placement and map mixing (2026-11-19, findings 12, 13)

- Screen `micro-har+dropout_site=pooled,dropout=0.15` and `micro-har+map_mixing=true,dropout_site=pooled,dropout=0.15`
  on HAPT, UCI-HAR, UP-Fall, DSADS, PAMAP2, 3 seeds (dry-run checked 2026-11-19, 30 runs, one terminal):
  `uv run python scripts/run_paper_datasets.py --keep --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" --only hapt uci_har up_fall dsads pamap2 --models "micro-har+map_mixing=true,dropout_site=pooled,dropout=0.15" "micro-har+dropout_site=pooled,dropout=0.15"`
- If map mixing helps: decide the TFLM export (r split 1x1 convs vs folding into a dense 1 x D conv) and measure it.
- BatchNorm recalibration was tested and not adopted (findings 13.2).

## Next architecture: MicroHAR

MicroHAR (`micro-har`: no stem shortcuts, linear stem 1, r = 2 / 4 / 8) and the ablation plan:
[docs/architecture-next.md](docs/architecture-next.md). First run on all 16 datasets: section 4 there.

- **UTD-MHAD r (decide after the run).** Run done: r = 4 gives 71.5 vs LW 69.2 (findings 9.1). r = 4 gives 1.05x LW's params (27 classes, the classifier
  dominates); r = 3 (measured 71.8, 0.83x) breaks the 2/4/8 rule; r = 2 (0.62x) untested. Side run:
  `micro-har+virtual_sensors=2` on utd_mhad, 3 seeds (not in parallel with terminal 1 on UTD-MHAD). If r = 2 holds,
  add a class term to the rule (r halved above 20 classes, applies only to UTD-MHAD); else keep r = 4 and footnote.

## Paper TODOs from 2026-11-17

1. **Shortcut ablation (paper 7.1) with today's runs.** `nano-har+residual=false,stem1_linear=true` (and C48 where
   it binds) on UTD-MHAD, HAPT, USC-HAD, PAMAP2, DSADS, 3 seeds, against `nano-har` / C48 (shortcuts),
   `nano-har+residual=false` (ReLU) and `nano-har+stem_shortcuts=stem2`. Not MicroHAR: r = 3 / 6 instead of 4 / 8.
   Numbers: docs/findings.md 4.9. Needs a generator for the ablation table (no hand-typed numbers in the paper).
   The same runs also serve the fusion-width ablation (7.2) once the `micro-har` runs are in (r 3/6 vs 4/8).
2. **Done 2026-11-17 (findings 8.4, keys mcu/mh/... in mcu/paper_mcu.py, paper 3.3, 4.1, 4.7, 6.3, 7.5).**
   Estimated vs measured latency, kernel level (paper 3.3 / 6.3). Flash the bench firmware with MicroHAR's
   operator lists (mcu/gen_ops.py, add `micro-har`) for 4-5 datasets, measure on the nRF5340, compare with
   `latency.micro_har_ms`. MicroHAR is held out from the latency fit, so this validates the model. About 30 min.
   Reflashes the board (ask first).
3. **Done 2026-11-17 for MicroHAR and LITEWAY-Light (findings 8.6, mcu/tflm/run.py).** Open: per-operator
   profile, int8 F1 with trained weights, other baselines.
   Estimated vs measured, whole model (paper 5.4 / 6.3). int8 TFLite export of MicroHAR and LITEWAY-Light,
   TFLM firmware, measure latency, peak RAM (arena), flash. Shows interpreter and flash overhead on top of the
   kernel estimate (HARena: LW 94 ms on HAPT vs our kernel estimate 23.3 ms). About half a day.

## Ablations for the paper (Section 7, agreed 2026-11-17)

Datasets UTD-MHAD, HAPT, USC-HAD, DSADS, PAMAP2, 3 seeds, against `micro-har`:
1. stem shortcuts / linear stem: half done (findings 4.9), runs exist with r = 3/6
2. fusion width 2/4/8 vs sqrt rule vs r = 4: sqrt variant = today's runs, r = 4 = cap 32 runs (findings 6.2-6.4)
3. mixing blocks as full convolutions: needs a code option
4. LeakyReLU in all blocks: needs a code option (stem_act=leaky covers only the stems)
5. memory layout: done (findings 8.4, paper 7.5)
6. views (short only / long only): `multi_scale=false` with n_mix 1 / 3, check it matches MicroHAR otherwise
7. pooling (mean, mixed, attention): options exist, attention needs latency-model support

## Baselines (ported 2026-11-17)

`random-forest` (tsfresh minimal features in NumPy, identical to tsfresh, HARena's forest settings), `tinierhar`,
`liteway` (full; dropout 0.8 as released, check against the LITEWAY repo), `cnn-har`. All train with
`scripts/run_paper_datasets.py --models ...`; the forest is fitted on the training windows (no validation use).
Open: CNN-HAR, TinierHAR, random forest runs on all 16 datasets x 3 seeds; latency of TinierHAR (GRU), LITEWAY
(full) and the forest (CNN-HAR and LITEWAY-Light measured, findings 8.5); forest size (tree nodes) for the paper; decide whether LITEWAY (full) goes into the paper (5.2 says
optional).

## Weakness analysis

The planned 70-run screen was replaced by targeted runs; results and verdicts are in docs/findings.md.

## Plan (as of 2026-11-13)

1. Tonight, 3 seeds (commands in the chat of 2026-11-13; logs night_g1..4.log): NanoHAR, A (`residual=false`), and
   B (`fine_blocks=1,residual=false`) with the new rule (`max_fused=32`) on the 7 many-channel datasets; A and B on
   the 9 others (the cap changes nothing there).
2. Analysis: (a) does the cap reduce overfitting (val - train loss gap) and keep or raise F1 on the 7 many-channel
   datasets, UMAFall and PAMAP2 must hold; (b) A vs NanoHAR: are the stem shortcuts needed; (c) B vs A: is the fine
   block at T/4 worth it. Decide the new baseline by F1 and cost (efficiency first). If the paired bootstrap refuses
   (SSD subject ids differ), match subjects by per-class window counts.
3. Then dropout on the new baseline: rate 0.1 / 0.5, `sensor_dropout`, `dropout_site=pooled`; seed 0 on UCA-EHAR,
   Daphnet, MHEALTH, HuGaDB, DSADS plus UCI-HAR as guard; winner to 3 seeds on all 16.
4. Then update the paper: Scaling with the Input (cap), results, ablations; decide on the input-adaptive contribution
   (docs/scaling-rule.md, section 5).

## Architecture findings

Keep [docs/findings.md](docs/findings.md) up to date after every experiment (numbers, seeds, verdict). It is the source
for the paper's ablation and discussion sections.

## Open

- Measure NanoHAR MCU latency (shown as n/a in the results figure).

## Random forest on the MCU (findings 11.3)

Now quantized like the networks (int8 input, features, thresholds, uint8 leaves, findings 11.13). Int8 macro-F1 of
all models done (`mcu/results/ptq.csv`, findings 11.12). Int8 firmware built and bit-exact on the host (11.14).
Seed-0 forests retrained, MHEALTH ids fixed in PTQ (11.15).
Open: board run of the int8 forest (`DATASETS_DIR=... sh mcu/forest/run_all.sh`), then the paper (5.4 setup, Fig. 5 and 7, Table 4, int8 F1 of all models).

## Cluster (2026-11-19)

Baseline runs can move to HAICORE or bwUniCluster 3.0 (MICRO_HAR_CLUSTER): `cluster/README.md` (Hydra + submitit, one Slurm task per dataset that trains all
models and seeds, same run folders as local). Not tried on the cluster yet: partition, account and MIG gres follow HARena's configs.
