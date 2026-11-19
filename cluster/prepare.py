"""Hydra entry point: download and preprocess datasets before training, on the login node (it has internet access).

    uv run --group cluster python cluster/prepare.py --multirun dataset=hapt,pamap2

Preprocessing (sessions, windows) is the same for every seed. The fold caches are per seed and are built by the
training tasks on the node-local SSD; folds=true builds those of `seed` here instead (for stage.fold_caches=true).
"""
from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).parent))
from common import LockedData, use_slurm_cpus  # noqa: E402


@hydra.main(version_base=None, config_path="config", config_name="prepare")
def main(cfg: DictConfig) -> None:
    use_slurm_cpus()
    t = cfg.train
    data = LockedData(str(cfg.dataset), cfg.paths.datasets_dir, float(t.window_time), int(cfg.seed),
                      int(t.num_folds), float(t.val_fraction))
    print(f"{cfg.dataset}: downloaded and preprocessed in {cfg.paths.datasets_dir}", flush=True)
    if not cfg.folds:
        return
    for i, split in enumerate(data.splits):
        data.fold(split, 64)  # builds (or verifies) the fold's sample cache
        print(f"{cfg.dataset} seed {cfg.seed}: fold {i + 1}/{len(data.splits)} cached", flush=True)


if __name__ == "__main__":
    main()
