"""Float32 against uint8 leaf probabilities: does the quantized forest predict the same on the test windows?

For each paper dataset, the forest of fold 0 of a `random-forest` run (seed 1, the one on the board) is applied to the
test windows of fold 0 with float32 leaves (the trained forest) and with uint8 leaves (the firmware). Writes
mcu/results/forest_quant_check.csv: agreement and the fold's macro-F1 for both.

    uv run python mcu/forest/check_quant.py --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets"
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from micro_har.baselines.random_forest import minimal_features, predict_flat, predict_flat_batch
from micro_har.benchmark import DATASETS
from micro_har.data import WharData
from micro_har.metrics import macro_f1

OUT = Path(__file__).resolve().parents[1] / "results" / "forest_quant_check.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--datasets", nargs="*")
    args = ap.parse_args()
    rows = []
    for ds in DATASETS:
        if args.datasets and ds.id not in args.datasets:
            continue
        run = Path("runs") / f"random-forest_{ds.id}_seed{args.seed}_window3s"
        cfg = json.loads((run / "result.json").read_text())["config"]
        data = WharData(ds.id, args.datasets_dir, cfg["window_time"], cfg["seed"], cfg["num_folds"], cfg["val_fraction"])
        loaders, _ = data.fold(data.splits[0], 256)
        xs, ys = zip(*((x.numpy(), y.numpy()) for y, x in loaders["test"]))
        x, y = np.concatenate(xs), np.concatenate(ys)
        flat = torch.load(run / "model_split_0.pt")["_extra_state"]
        feats = minimal_features(x).astype(np.float32)
        p_float = predict_flat_batch(flat, feats)
        p_uint8 = predict_flat_batch(flat, feats, quantized=True)
        # the vectorized walk must equal the per-window reference
        if not np.array_equal(p_float[:50], predict_flat(flat, feats[:50])):
            raise SystemExit(f"{ds.id}: predict_flat_batch disagrees with predict_flat")
        k = ds.K
        cm = lambda p: np.bincount(y * k + p, minlength=k * k).reshape(k, k)  # noqa: E731
        row = {"dataset": ds.id, "windows": len(y), "agree": float(np.mean(p_float == p_uint8)),
               "changed": int(np.sum(p_float != p_uint8)), "f1_float": macro_f1(cm(p_float)),
               "f1_uint8": macro_f1(cm(p_uint8))}
        print(row, flush=True)
        rows.append(row)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
