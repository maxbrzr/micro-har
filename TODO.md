# TODO

## Missing runs for the paper (11 datasets × 2 models × 3 seeds = 66 runs)

One dataset at a time: download, train both models on 3 seeds, delete. Fold caches are removed after each seed.
Finished runs are skipped, and an interrupted or failed dataset is kept, so rerunning continues.

```bash
uv run python scripts/run_paper_datasets.py --dry-run
```

```bash
uv run python scripts/run_paper_datasets.py
```

## After the runs

Regenerate the paper's results figure, table, CSV, and variables.tex:

```bash
uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
```

Then reread the dataset-specific sentences in Section 6.1 and 6.2 (marked with a check comment).
