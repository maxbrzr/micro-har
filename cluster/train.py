"""Hydra entry point: train every listed model on one dataset, for every listed seed, locally or as one Slurm task.

    uv run --group cluster python cluster/train.py dataset=hapt models=[micro-har,liteway-light] seeds=[0]
    uv run --group cluster python cluster/train.py --multirun hydra/launcher=gpu_full \\
        dataset=hapt,pamap2 models=[cnn-har,tinierhar,liteway,tinyhar,mlp-har,random-forest]

One task per dataset: for each seed the dataset is loaded once, and each fold is loaded once and trained with every
model before the next fold, so the models share the loading work. Runs go to
<paths.runs_dir>/<model>_<dataset>_seed<seed>_window3s, the same folders and files as nano-har-train and
scripts/run_paper_datasets.py (same order of seeding, loading and training per fold, so the same results), and can be
copied into runs/ for the paper scripts. Finished runs are skipped, interrupted ones resume at their next fold, so a
sweep that hit the time limit continues when it is submitted again. A model that fails is reported and the others go
on; the task fails at the end so Slurm shows it.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).parent))
from common import LockedData, stage, use_slurm_cpus, wait_prepared  # noqa: E402

from nano_har.registry import canonical_model  # noqa: E402
from nano_har.train import (TrainConfig, parse_splits, resolve_device, run_experiment, run_name,  # noqa: E402
                            seed_everything)


class OneFoldAtATime:
    """Passes the dataset through, but loads each fold once for all models: the loaders of the fold being trained
    are kept, any other fold (run_experiment checks one when it resumes) is loaded without being kept."""

    def __init__(self, data: LockedData):
        self.data, self.current, self.loaded = data, None, None

    def keep(self, index: int, batch_size: int) -> None:
        self.current, self.loaded = index, None  # drop the previous fold's samples first
        self.loaded = self.data.fold(self.data.splits[index], batch_size)

    def fold(self, split, batch_size: int):
        if self.current is not None and split is self.data.splits[self.current]:
            return self.loaded
        return self.data.fold(split, batch_size)

    def __getattr__(self, name):
        return getattr(self.data, name)


def complete(path: Path) -> bool:
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return result["completed"] == result["n_splits"]


@hydra.main(version_base=None, config_path="config", config_name="train")
def main(cfg: DictConfig) -> None:
    use_slurm_cpus()
    t, dataset = cfg.train, str(cfg.dataset)
    runs_dir, device = Path(cfg.paths.runs_dir), resolve_device(str(cfg.device))
    models = [canonical_model(str(m)) for m in cfg.models]
    seeds = [int(s) for s in cfg.seeds]
    print(f"{dataset}: models {', '.join(models)}, seeds {seeds}, device {device}", flush=True)
    failed: list[str] = []
    datasets_dir = None  # staged on the first seed that has work
    for seed in seeds:
        runs = {m: TrainConfig(model=m, dataset=dataset, window_time=float(t.window_time), seed=seed,
                               num_folds=int(t.num_folds), epochs=int(t.epochs), batch_size=int(t.batch_size),
                               lr=float(t.lr), weight_decay=float(t.weight_decay), patience=int(t.patience),
                               class_weights=bool(t.class_weights), lr_patience=int(t.lr_patience),
                               val_fraction=float(t.val_fraction)) for m in models}
        todo = [m for m, run in runs.items() if cfg.override or cfg.splits is not None
                or not complete(runs_dir / run_name(m, dataset, seed, run.window_time) / "result.json")]
        for m in models:
            if m not in todo:
                print(f"{run_name(m, dataset, seed, float(t.window_time))}: already complete", flush=True)
        if not todo:
            continue
        if datasets_dir is None:
            wait_prepared(cfg.paths.datasets_dir, dataset, float(cfg.prepare_wait_hours))
            datasets_dir = stage(cfg.paths.datasets_dir, dataset, str(cfg.stage.mode).lower(),
                                 bool(cfg.stage.fold_caches))
        seed_everything(seed)
        data = OneFoldAtATime(LockedData(dataset, datasets_dir, float(t.window_time), seed,
                                         int(t.num_folds), float(t.val_fraction)))
        folds = parse_splits(None if cfg.splits is None else str(cfg.splits), len(data.splits))
        for i in folds:
            data.keep(i, int(t.batch_size))
            for m in todo:
                if f"{m} seed {seed}" in failed:
                    continue
                # override=true starts each run fresh once, at its first fold; later folds add to it
                fresh = bool(cfg.override) and i == folds[0]
                try:
                    run_experiment(runs[m], data, runs_dir, device, str(i), fresh)
                except Exception:
                    traceback.print_exc()
                    failed.append(f"{m} seed {seed}")
                    print(f"{dataset}: {m} seed {seed} failed at fold {i}, continuing with the other models", flush=True)
        for m in todo:
            path = runs_dir / run_name(m, dataset, seed, float(t.window_time)) / "result.json"
            if path.exists():
                r = json.loads(path.read_text())
                print(f"{path.parent.name}: {r['completed']}/{r['n_splits']} folds"
                      + (f", pooled macro-F1 {r['test_f1_pooled']:.4f}" if r["completed"] == r["n_splits"] else ""),
                      flush=True)
    if failed:
        raise SystemExit(f"{dataset}: failed runs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
