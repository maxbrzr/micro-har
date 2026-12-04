"""Hydra entry point: get datasets ready for training, on the login node (it has internet access, compute nodes not).

    uv run --group cluster python cluster/prepare.py --multirun dataset=hapt,pamap2

mode=download (default): only download. Extraction, parsing and windowing then run in each dataset's training task,
on its CPUs and the node-local SSD, once per dataset (one task per dataset), instead of on the shared login node.
mode=full: also preprocess here (sessions, windows), e.g. to check a dataset copied from elsewhere; folds=true then
also builds the fold caches of `seed` (only useful with training's stage.fold_caches=true).
Either way the dataset gets a marker file that training tasks wait for, so both can be started at the same time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).parent))
from common import MARKERS, LockedData, locked, mark_prepared, use_slurm_cpus  # noqa: E402

from micro_har.data import download  # noqa: E402


@hydra.main(version_base=None, config_path="config", config_name="prepare")
def main(cfg: DictConfig) -> None:
    use_slurm_cpus()
    t, dataset, mode = cfg.train, str(cfg.dataset), str(cfg.mode)
    if mode not in MARKERS:
        raise SystemExit(f"mode must be one of {', '.join(MARKERS)}")
    if mode == "download":
        with locked(Path(cfg.paths.datasets_dir) / dataset / ".lock-preprocessing"):
            download(dataset, cfg.paths.datasets_dir, float(t.window_time))
        mark_prepared(cfg.paths.datasets_dir, dataset, mode)  # training tasks waiting for it start now
        print(f"{dataset}: downloaded to {cfg.paths.datasets_dir}", flush=True)
        return
    data = LockedData(dataset, cfg.paths.datasets_dir, float(t.window_time), int(cfg.seed),
                      int(t.num_folds), float(t.val_fraction))
    mark_prepared(cfg.paths.datasets_dir, dataset, mode)
    print(f"{dataset}: downloaded and preprocessed in {cfg.paths.datasets_dir}", flush=True)
    if not cfg.folds:
        return
    for i, split in enumerate(data.splits):
        data.fold(split, 64)  # builds (or verifies) the fold's sample cache
        print(f"{cfg.dataset} seed {cfg.seed}: fold {i + 1}/{len(data.splits)} cached", flush=True)


if __name__ == "__main__":
    main()
