"""Compare two models by pooled macro-F1 with a paired subject bootstrap.

The mean of per-fold macro-F1 changes its class set from fold to fold and weighs every fold equally,
whatever its size. Pooling sums confusion counts over all test windows and computes macro-F1 once
(Forman & Scholz, SIGKDD Explorations 2010). Uncertainty comes from resampling whole subjects, using the
same draw for both models. With several seeds, each draw averages the seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .train import run_name


def macro_f1(cm: np.ndarray) -> float:
    """Macro-F1 of cm[true, pred] over the classes that occur; wrong predictions always count against F1."""
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return float(f1[cm.sum(1) > 0].mean())


def load_subject_cms(result_path: Path) -> dict[str, np.ndarray]:
    result = json.loads(Path(result_path).read_text())
    if result["completed"] != result["n_splits"]:
        raise SystemExit(f"{result_path}: only {result['completed']}/{result['n_splits']} folds are complete")
    cms: dict[str, np.ndarray] = {}
    for split in result["splits"]:
        if "test_confusion_by_subject" not in split:
            raise SystemExit(f"{result_path}: no confusion matrices; rerun with --backfill")
        for subject, cm in split["test_confusion_by_subject"].items():
            cms[subject] = np.asarray(cm)
    return cms


def paired_bootstrap(runs_a: list[dict[str, np.ndarray]], runs_b: list[dict[str, np.ndarray]],
                     n_boot: int = 10_000, seed: int = 0) -> np.ndarray:
    """Bootstrap of macro-F1(b) - macro-F1(a). Each run maps subject -> confusion matrix; runs are seeds."""
    subjects = sorted(runs_a[0])
    if any(sorted(run) != subjects for run in runs_a + runs_b):
        raise ValueError("all runs must cover the same test subjects")
    cube = lambda run: np.stack([run[s] for s in subjects])  # noqa: E731
    a, b = [cube(r) for r in runs_a], [cube(r) for r in runs_b]
    draws = np.random.default_rng(seed).integers(0, len(subjects), size=(n_boot, len(subjects)))
    return np.array([
        np.mean([macro_f1(x[i].sum(0)) for x in b]) - np.mean([macro_f1(x[i].sum(0)) for x in a])
        for i in draws
    ])


def backfill(run_dir: Path, datasets_dir: Path) -> None:
    """Add per-subject confusion matrices to an older run by re-running its checkpoints (no training)."""
    import torch

    from .data import WharData
    from .registry import build_model
    from .train import TrainConfig, confusion_by_subject, evaluate

    path = run_dir / "result.json"
    result = json.loads(path.read_text())
    cfg = TrainConfig(**result["config"])
    data = WharData(cfg.dataset, datasets_dir, cfg.window_time, cfg.seed, cfg.num_folds, cfg.val_subjects)
    device = torch.device("cpu")
    for entry in result["splits"]:
        split = data.splits[entry["split"]]
        loaders, _ = data.fold(split, 512)
        _, sample = next(iter(loaders["test"]))
        model = build_model(cfg.model, sample.shape[1], sample.shape[2], data.n_classes)
        model.load_state_dict(torch.load(run_dir / f"model_split_{entry['split']}.pt", map_location=device))
        again = evaluate(model, loaders["test"], data.n_classes, device)
        if abs(again["accuracy"] - entry["test"]["accuracy"]) > 1e-6:
            raise SystemExit(f"{run_dir} fold {entry['split']}: checkpoint does not reproduce the saved accuracy")
        entry["test_confusion_by_subject"] = confusion_by_subject(
            model, loaders["test"], data.test_subjects(split), data.n_classes, device
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="liteway-light", help="baseline model")
    ap.add_argument("--b", default="nano-har", help="model compared against the baseline")
    ap.add_argument("--dataset", default="hapt")
    ap.add_argument("--seeds", default="0", help="comma-separated seeds; each needs a finished run per model")
    ap.add_argument("--window-time", type=float, default=3.0)
    ap.add_argument("--val-subjects", type=int, default=0)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--backfill", action="store_true", help="add confusion matrices to older runs from checkpoints")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",")]
    runs: dict[str, list[dict[str, np.ndarray]]] = {}
    for model in (args.a, args.b):
        runs[model] = []
        for seed in seeds:
            run_dir = args.runs_dir / run_name(model, args.dataset, seed, args.window_time, args.val_subjects)
            if args.backfill and '"test_confusion_by_subject"' not in (run_dir / "result.json").read_text():
                backfill(run_dir, args.datasets_dir)
            runs[model].append(load_subject_cms(run_dir / "result.json"))

    print(f"{args.dataset}, {args.window_time:g} s, seeds {seeds}, {len(runs[args.a][0])} test subjects")
    print(f"{'model':16s} {'pooled macro-F1':>16s} {'per seed':>24s} {'worst subject (windows)':>26s}")
    pooled = {}
    for model, model_runs in runs.items():
        scores = [macro_f1(sum(run.values())) for run in model_runs]
        pooled[model] = float(np.mean(scores))
        per_subject = {s: macro_f1(cm) for s, cm in model_runs[0].items()}
        worst = min(per_subject, key=per_subject.get)
        print(f"{model:16s} {100 * pooled[model]:16.1f} {' '.join(f'{100 * x:.1f}' for x in scores):>24s} "
              f"{100 * per_subject[worst]:15.1f} ({int(model_runs[0][worst].sum())})")
    diff = paired_bootstrap(runs[args.a], runs[args.b], args.n_boot)
    low, high = np.percentile(diff, [2.5, 97.5])
    print(f"{args.b} - {args.a}: {100 * (pooled[args.b] - pooled[args.a]):+.1f} points, "
          f"95% subject-bootstrap CI [{100 * low:+.1f}, {100 * high:+.1f}]")
    if len(seeds) < 3:
        print("note: fewer than 3 seeds, so this interval does not cover seed-to-seed variation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
