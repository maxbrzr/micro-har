"""Hydra entry point (optional): download and preprocess one dataset and build the fold caches of one seed.

    uv run --group cluster python cluster/prepare.py --multirun hydra/launcher=cpu dataset=hapt,pamap2 seed=0,1,2

Training builds missing caches itself (under the same locks), so this only moves that work into CPU jobs before the
GPU jobs start. Downloads need internet access: if the compute nodes have none, run it once per dataset on the login
node with the basic launcher (seed=0 is enough for the download), or copy the datasets folder from a local machine.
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
    for i, split in enumerate(data.splits):
        data.fold(split, 64)  # builds (or verifies) the fold's sample cache
        print(f"{cfg.dataset} seed {cfg.seed}: fold {i + 1}/{len(data.splits)} cached", flush=True)


if __name__ == "__main__":
    main()
