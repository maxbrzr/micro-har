"""Score the int8 post-training quantization results of mcu/ptq/run.py like the float results.

Per model, dataset, and seed: pool the test confusion matrices of all folds (complete runs only) and compute
macro-F1 for the float model and its int8 version. Writes mcu/results/ptq.csv, one row per model and dataset with
the means over seeds, and prints the mean over datasets per model.

    uv run python mcu/ptq/score.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NANO_HAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NANO_HAR / "src"))

from nano_har.benchmark import DATASETS  # noqa: E402
from nano_har.metrics import macro_f1  # noqa: E402

RESULTS = NANO_HAR / "mcu" / "ptq_results"
OUT = NANO_HAR / "mcu" / "results" / "ptq.csv"


def main() -> None:
    groups: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for path in RESULTS.glob("*/*.json"):
        r = json.loads(path.read_text())
        groups[(r["model"], r["dataset"], r["seed"])].append(r)
    per_seed = {}
    for (model, dataset, seed), folds in groups.items():
        run = json.loads((NANO_HAR / "runs" / f"{model}_{dataset}_seed{seed}_window3s" / "result.json").read_text())
        if len(folds) != run["n_splits"]:
            continue  # incomplete: not scored
        pool = lambda key: sum(np.asarray(cm) for f in folds for cm in f[key].values())  # noqa: E731
        per_seed[(model, dataset, seed)] = dict(
            f1_float=100 * macro_f1(pool("float_confusion_by_subject")),
            f1_int8=100 * macro_f1(pool("int8_confusion_by_subject")),
            agree=sum(f["agree"] * f["windows"] for f in folds) / sum(f["windows"] for f in folds),
            float_matches_run=all(f["float_matches_run"] for f in folds),
            fp32_tflite_agree=min((f["fp32_tflite_agree"] for f in folds if f.get("fp32_tflite_agree") is not None),
                                  default=None))
    rows = []
    models = sorted({k[0] for k in per_seed})
    for model in models:
        for ds in DATASETS:
            seeds = sorted(s for (m, d, s) in per_seed if m == model and d == ds.id)
            if not seeds:
                continue
            rs = [per_seed[(model, ds.id, s)] for s in seeds]
            row = dict(model=model, dataset=ds.id, seeds=len(seeds),
                       f1_float=np.mean([r["f1_float"] for r in rs]), f1_int8=np.mean([r["f1_int8"] for r in rs]),
                       agree=np.mean([r["agree"] for r in rs]),
                       float_matches_run=all(r["float_matches_run"] for r in rs),
                       fp32_tflite_agree=min((r["fp32_tflite_agree"] for r in rs if r["fp32_tflite_agree"] is not None),
                                             default=""))
            row["delta"] = row["f1_int8"] - row["f1_float"]
            rows.append(row)
    if not rows:
        raise SystemExit("no complete runs yet")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"{'model':15s} {'datasets':>8s} {'seeds':>5s} {'float':>6s} {'int8':>6s} {'delta':>6s} {'agree':>6s}  float=run")
    for model in models:
        rs = [r for r in rows if r["model"] == model]
        print(f"{model:15s} {len(rs):8d} {min(r['seeds'] for r in rs):5d} {np.mean([r['f1_float'] for r in rs]):6.1f} "
              f"{np.mean([r['f1_int8'] for r in rs]):6.1f} {np.mean([r['delta'] for r in rs]):+6.1f} "
              f"{np.mean([r['agree'] for r in rs]):6.3f}  {all(r['float_matches_run'] for r in rs)}")


if __name__ == "__main__":
    main()
