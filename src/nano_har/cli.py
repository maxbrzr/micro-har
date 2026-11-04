"""`nano-har-train`: train CNN-HAR, LITEWAY-Light or NanoHAR on HAPT."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

D = {"formatter_class": argparse.ArgumentDefaultsHelpFormatter}
MODEL_CHOICES = ["cnn-har", "liteway-light", "nano-har"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, **D)
    ap.add_argument("--model", required=True, choices=MODEL_CHOICES)
    ap.add_argument("--dataset", default="hapt", help="whar-datasets id")
    ap.add_argument("--datasets-dir", type=Path, default=Path("datasets"), help="download and cache location")
    ap.add_argument("--output-dir", type=Path, default=Path("runs"))
    ap.add_argument("--window-time", type=float, default=3.0, help="window length in seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-folds", type=int, default=10, help="subject-independent folds")
    ap.add_argument("--splits", help="folds to run, e.g. 0,1,4-6 (default: all)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10, help="early-stopping patience in epochs")
    ap.add_argument("--no-class-weights", action="store_true", help="use unweighted cross-entropy")
    ap.add_argument("--val-subjects", type=int, default=0,
                    help="validate on N whole training subjects instead of windows of the training subjects")
    ap.add_argument("--device", default="auto", help="auto (MPS, then CUDA, then CPU), cpu, mps, cuda or cuda:N")
    ap.add_argument("--override", action="store_true", help="start fresh instead of resuming finished folds")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Imported here so --help stays instant.
    from .data import WharData
    from .train import TrainConfig, resolve_device, run_experiment, seed_everything

    cfg = TrainConfig(
        model=args.model, dataset=args.dataset, window_time=args.window_time, seed=args.seed,
        num_folds=args.num_folds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience, class_weights=not args.no_class_weights,
        val_subjects=args.val_subjects,
    )
    seed_everything(cfg.seed)
    data = WharData(cfg.dataset, args.datasets_dir, cfg.window_time, cfg.seed, cfg.num_folds, cfg.val_subjects)
    run_dir = run_experiment(cfg, data, args.output_dir, resolve_device(args.device), args.splits, args.override)
    result = json.loads((run_dir / "result.json").read_text())
    if result["completed"]:
        print(f"{result['completed']}/{result['n_splits']} folds, test macro-F1 "
              f"{result['test_f1_mean']:.4f} ± {result['test_f1_std']:.4f}")
    print(f"results: {run_dir / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
