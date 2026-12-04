"""Compare NanoHAR variants with NanoHAR and LITEWAY-Light on the seeds every model has finished.

Prints pooled macro-F1 per dataset, the difference of each variant to NanoHAR, and the mean over datasets.

    uv run python scripts/compare_variants.py "nano-har+view_pool=mixed" "nano-har+dropout_site=pooled"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from micro_har.benchmark import DATASETS, SEEDS
from micro_har.registry import canonical_model
from micro_har.train import run_name

BASE, LW = "nano-har", "liteway-light"


def f1(runs_dir: Path, model: str, dataset: str, seed: int) -> float | None:
    path = runs_dir / run_name(model, dataset, seed, 3.0) / "result.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    return 100 * r["test_f1_pooled"] if r["completed"] == r["n_splits"] else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    variants = [canonical_model(v) for v in args.variants]
    models = [LW, BASE, *variants]

    print(f"{'dataset':13s} {'C':>3s} {'seeds':>5s} {'LW':>6s} {'NH':>6s} " + " ".join(f"{'V' + str(i + 1):>13s}" for i in range(len(variants))))
    deltas: dict[str, list[float]] = {v: [] for v in variants}
    for ds in DATASETS:
        # Only seeds that every model finished, so all columns average the same folds.
        seeds = [s for s in SEEDS if all(f1(args.runs_dir, m, ds.id, s) is not None for m in models)]
        if not seeds:
            continue
        mean = {m: sum(f1(args.runs_dir, m, ds.id, s) for s in seeds) / len(seeds) for m in models}
        cells = []
        for v in variants:
            d = mean[v] - mean[BASE]
            deltas[v].append(d)
            cells.append(f"{mean[v]:5.1f} ({d:+4.1f})")
        print(f"{ds.id:13s} {ds.C:3d} {len(seeds):5d} {mean[LW]:6.1f} {mean[BASE]:6.1f} " + " ".join(f"{c:>13s}" for c in cells))
    print()
    for i, v in enumerate(variants):
        d = deltas[v]
        if d:
            print(f"V{i + 1} {v}: mean {sum(d) / len(d):+.2f} vs NanoHAR over {len(d)} datasets, better on {sum(x > 0 for x in d)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
