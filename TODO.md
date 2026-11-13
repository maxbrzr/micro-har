# TODO

All 16 datasets × 2 models × 3 seeds are complete. `scripts/run_paper_datasets.py` reruns only missing runs.

## After new runs

Regenerate the paper's results figure, table, CSV, and variables.tex:

```bash
uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
```

Then reread the dataset-specific sentences in Section 6.1 and 6.2 (marked with a check comment).

## Weakness ablation screen (see docs/weakness-analysis.md)

Seed 0, 7 variants on the 7 losing datasets plus 3 guard datasets (70 runs). Datasets are downloaded and deleted as
before. HAPT and UniMiB-SHAR are on disk now and are deleted afterwards unless `--keep` is given.

```bash
uv run python scripts/run_paper_datasets.py --seeds 0 --only uca_ehar uci_har daphnet up_fall dsads mhealth hugadb hapt unimib_shar wisdm --models "nano-har+view_pool=mixed" "nano-har+view_pool=mean" "nano-har+dropout_site=pooled" "nano-har+dropout=0.0" "nano-har+dropout_site=pooled,view_pool=mixed" "nano-har+n_strides=2" "nano-har+fusion_scale=2.0" --dry-run
```

Then without `--dry-run` (with `caffeinate -is` and `2>&1 | tee ablation.log` for the night). Compare:

```bash
uv run python scripts/compare_variants.py "nano-har+view_pool=mixed" "nano-har+view_pool=mean" "nano-har+dropout_site=pooled" "nano-har+dropout=0.0" "nano-har+dropout_site=pooled,view_pool=mixed" "nano-har+n_strides=2" "nano-har+fusion_scale=2.0"
```

Winners go to 3 seeds on all 16 datasets before they replace the default.

## Architecture findings

Keep [docs/findings.md](docs/findings.md) up to date after every experiment (numbers, seeds, verdict). It is the source
for the paper's ablation and discussion sections.

## Open

- Measure NanoHAR MCU latency (shown as n/a in the results figure).
