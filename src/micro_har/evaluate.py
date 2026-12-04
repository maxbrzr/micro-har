"""Compare models by pooled macro-F1 with a paired subject bootstrap.

Every model is scored the same way, per seed: sum the test confusion matrices of all folds, compute each
class's F1 from those counts, then average the classes that occur (Forman & Scholz, SIGKDD Explorations
2010). Seeds are averaged last. The mean of per-fold macro-F1 is shown only as a secondary number: its class
set changes between folds and it weighs every fold equally, whatever its size.

Uncertainty comes from resampling whole subjects, using the same draws for every model. A comparison is
refused unless the runs share one training protocol, the same seeds and the same test windows.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .metrics import macro_f1, per_class_f1
from .registry import canonical_model
from .train import TrainConfig, run_name

SubjectCMs = dict[str, np.ndarray]


@dataclass(frozen=True)
class Run:
    model: str
    seed: int
    config: dict
    cms: SubjectCMs
    params: int
    fold_mean: float


def load_subject_cms(result_path: Path) -> SubjectCMs:
    return load_run(result_path).cms


def load_run(result_path: Path) -> Run:
    result = json.loads(Path(result_path).read_text())
    if result["completed"] != result["n_splits"]:
        raise SystemExit(f"{result_path}: only {result['completed']}/{result['n_splits']} folds are complete")
    cms: SubjectCMs = {}
    for split in result["splits"]:
        if "test_confusion_by_subject" not in split:
            raise SystemExit(f"{result_path}: no confusion matrices; train it again with this version")
        for subject, cm in split["test_confusion_by_subject"].items():
            if subject in cms:
                raise SystemExit(f"{result_path}: subject {subject} is tested in more than one fold")
            cms[subject] = np.asarray(cm)
    config = {**asdict(TrainConfig()), **result["config"]}  # fields newer than the run take their defaults
    return Run(config["model"], config["seed"], config, cms, result["splits"][0]["params"], result["test_f1_mean"])


def check_comparable(runs: list[Run]) -> None:
    """Stop unless all runs differ only in model and seed and were tested on identical windows."""
    protocol = lambda run: {k: v for k, v in run.config.items() if k not in ("model", "seed")}  # noqa: E731
    support = lambda run: {s: cm.sum(1).tolist() for s, cm in run.cms.items()}  # noqa: E731
    first = runs[0]
    for run in runs[1:]:
        if protocol(run) != protocol(first):
            diff = sorted(k for k in protocol(first) if protocol(run)[k] != protocol(first)[k])
            raise SystemExit(f"{run.model} seed {run.seed} used a different protocol than {first.model}: {diff}")
        if support(run) != support(first):
            raise SystemExit(f"{run.model} seed {run.seed} was tested on different windows than {first.model}")


def paired_bootstrap(runs_a: list[SubjectCMs], runs_b: list[SubjectCMs],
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


def two_sided_p(diff: np.ndarray) -> float:
    """Approximate two-sided bootstrap p-value for a difference of zero."""
    tail = min((diff <= 0).sum(), (diff >= 0).sum())
    return min(1.0, 2 * (tail + 1) / (len(diff) + 1))


def holm(ps: list[float]) -> list[float]:
    """Holm-adjusted p-values, for comparing several variants against one baseline."""
    adjusted = [1.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, (len(ps) - rank) * ps[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def report(runs: dict[str, list[Run]], baseline: str, n_boot: int) -> str:
    """The comparison as text. `runs` maps each model to one Run per seed, in the same seed order."""
    models = list(runs)
    pooled = {m: [sum(r.cms.values()) for r in runs[m]] for m in models}
    scores = {m: [macro_f1(cm) for cm in pooled[m]] for m in models}
    first = runs[models[0]][0]
    seeds = [r.seed for r in runs[models[0]]]
    lines = [f"{first.config['dataset']}, {first.config['window_time']:g} s, seeds {seeds}, "
             f"{len(first.cms)} test subjects, {int(pooled[models[0]][0].sum())} test windows", ""]

    lines.append(f"{'':4s} {'pooled macro-F1':>16s} {'seed sd':>8s} {'accuracy':>9s} {'fold mean':>10s} "
                 f"{'worst subject':>14s} {'params':>8s}  model")
    for i, m in enumerate(models):
        accuracy = np.mean([np.trace(cm) / cm.sum() for cm in pooled[m]])
        fold_mean = np.mean([r.fold_mean for r in runs[m]])
        by_subject = [np.mean([macro_f1(r.cms[s]) for r in runs[m]]) for s in sorted(first.cms)]
        sd = np.std(scores[m], ddof=1) if len(seeds) > 1 else float("nan")
        lines.append(f"[{i}]  {100 * np.mean(scores[m]):16.1f} {100 * sd:8.1f} {100 * accuracy:9.1f} "
                     f"{100 * fold_mean:10.1f} {100 * min(by_subject):14.1f} {runs[m][0].params:8d}  {m}")

    lines += ["", "per-class F1, pooled over folds (mean over seeds)",
              f"{'class':>5s} {'windows':>8s} " + " ".join(f"{f'[{i}]':>6s}" for i in range(len(models)))]
    per_class = {m: np.mean([per_class_f1(cm) for cm in pooled[m]], axis=0) for m in models}
    support = pooled[models[0]][0].sum(1)
    for c in np.flatnonzero(support):
        lines.append(f"{c:5d} {support[c]:8d} " + " ".join(f"{per_class[m][c]:6.2f}" for m in models))

    others = [m for m in models if m != baseline]
    diffs = [paired_bootstrap([r.cms for r in runs[baseline]], [r.cms for r in runs[m]], n_boot) for m in others]
    adjusted = holm([two_sided_p(d) for d in diffs])
    lines += ["", f"difference from {baseline} (paired subject bootstrap, same draws for every model)",
              f"{'points':>7s} {'95% CI':>18s} {'P(diff>0)':>10s} {'Holm p':>8s}  model"]
    for m, d, p in zip(others, diffs, adjusted):
        low, high = np.percentile(d, [2.5, 97.5])
        delta = np.mean(scores[m]) - np.mean(scores[baseline])
        lines.append(f"{100 * delta:+7.1f} [{100 * low:+7.1f}, {100 * high:+7.1f}] {(d > 0).mean():10.2f} {p:8.3f}  {m}")
    if len(seeds) < 3:
        lines += ["", "note: fewer than 3 seeds, so the intervals do not cover seed-to-seed variation"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["liteway-light", "nano-har"],
                    help="models to compare, e.g. cnn-har liteway-light nano-har+n_mix=2")
    ap.add_argument("--baseline", help="model the others are compared with (default: the first of --models)")
    ap.add_argument("--dataset", default="hapt")
    ap.add_argument("--seeds", default="0", help="comma-separated seeds; each needs a finished run per model")
    ap.add_argument("--window-time", type=float, default=3.0)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args(argv)

    models = list(dict.fromkeys(canonical_model(m) for m in args.models))
    baseline = canonical_model(args.baseline) if args.baseline else models[0]
    if baseline not in models:
        models.insert(0, baseline)
    if len(models) < 2:
        ap.error("--models needs at least two different models")

    seeds = [int(s) for s in args.seeds.split(",")]
    runs: dict[str, list[Run]] = {}
    for model in models:
        runs[model] = []
        for seed in seeds:
            run_dir = args.runs_dir / run_name(model, args.dataset, seed, args.window_time)
            if not (run_dir / "result.json").exists():
                raise SystemExit(f"{run_dir}: no finished run")
            runs[model].append(load_run(run_dir / "result.json"))
    check_comparable([run for model_runs in runs.values() for run in model_runs])
    print(report(runs, baseline, args.n_boot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
