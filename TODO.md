# TODO

All 16 datasets × 2 models × 3 seeds are complete. `scripts/run_paper_datasets.py` reruns only missing runs.

## After new runs

Regenerate the paper's results figure, table, CSV, and variables.tex:

```bash
uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
```

Then reread the dataset-specific sentences in Section 6.1 and 6.2 (marked with a check comment).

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
