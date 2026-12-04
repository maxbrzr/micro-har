"""Shared by cluster/train.py and cluster/prepare.py: dataset access that is safe for parallel Slurm tasks.

whar-datasets caches its work on disk. Download, parsing and windowing do not depend on the seed, the per-fold
sample caches do (the folds come from the seed). Two tasks that build the same cache at the same time can corrupt
it, so each build runs under an exclusive file lock: one lock per dataset for the preprocessing, one per dataset
and seed for the fold caches. Training itself runs outside the locks, so tasks on the same data still train in
parallel. Locks are `flock` on files next to the data, which works on the shared file systems of HAICORE and bwUniCluster.
"""
from __future__ import annotations

import fcntl
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import socket

import torch
import yaml
from omegaconf import OmegaConf

from micro_har.data import WharData

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """Read KEY=VALUE lines from the repository's .env (if there is one) into the environment, before Hydra builds
    the config (paths.root reads MICRO_HAR_ROOT, the launchers MICRO_HAR_CLUSTER). Variables already set in the shell
    win. Blank lines and # comments are skipped, `export ` prefixes and surrounding quotes are allowed."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), os.path.expanduser(os.path.expandvars(value)))


load_env()

# Host name prefixes of the clusters' login and compute nodes, for when MICRO_HAR_CLUSTER is not set.
HOSTS = {"haic": "haicore", "uc3": "bwuni"}


def cluster_name() -> str:
    name = os.environ.get("MICRO_HAR_CLUSTER") or next(
        (c for prefix, c in HOSTS.items() if socket.gethostname().startswith(prefix)), None)
    if name is None:
        raise SystemExit("unknown cluster: set MICRO_HAR_CLUSTER to one of the profiles in cluster/clusters.yaml")
    return name


def cluster_setting(launcher: str, key: str):
    """${cluster:<launcher>,<key>} in the launcher configs: the value from cluster/clusters.yaml for this cluster."""
    profiles = yaml.safe_load((Path(__file__).parent / "clusters.yaml").read_text())
    name = cluster_name()
    if name not in profiles:
        raise SystemExit(f"MICRO_HAR_CLUSTER={name}: no such profile in cluster/clusters.yaml ({', '.join(profiles)})")
    return profiles[name][launcher][key]


OmegaConf.register_new_resolver("cluster", cluster_setting, replace=True)


@contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class LockedData:
    """WharData whose construction and fold loading hold the dataset's locks; everything else is passed through."""

    def __init__(self, dataset: str, datasets_dir: str | Path, window_time: float, seed: int, num_folds: int,
                 val_fraction: float):
        root = Path(datasets_dir) / dataset
        self._fold_lock = root / f".lock-folds-seed{seed}"
        with locked(root / ".lock-preprocessing"):
            self._data = WharData(dataset, datasets_dir, window_time, seed, num_folds, val_fraction)

    def fold(self, split, batch_size: int):
        with locked(self._fold_lock):
            return self._data.fold(split, batch_size)

    def __getattr__(self, name):
        return getattr(self._data, name)


# Written by cluster/prepare.py when a dataset is ready for training: downloaded (mode=download, the rest of the
# preprocessing happens in the training task) or downloaded and preprocessed (mode=full).
MARKERS = {"download": ".downloaded", "full": ".prepared"}


def mark_prepared(datasets_dir: str | Path, dataset: str, mode: str) -> None:
    (Path(datasets_dir) / dataset / MARKERS[mode]).write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))


def wait_prepared(datasets_dir: str | Path, dataset: str, max_hours: float) -> None:
    """Inside a Slurm job, wait until cluster/prepare.py has finished this dataset (either mode).

    Compute nodes have no internet access, so a task must not start on a dataset that the login node is still
    downloading; with this, prepare.py and the training sweep can be started at the same time. Outside Slurm nothing
    is waited for (a local run downloads and preprocesses by itself). Waiting holds the job's GPU, so prepare in the
    order of the sweep.
    """
    if "SLURM_JOB_ID" not in os.environ:
        return
    root, minutes = Path(datasets_dir) / dataset, 0
    marker = root / MARKERS["download"]
    while not any((root / m).exists() for m in MARKERS.values()):
        if minutes > max_hours * 60:
            raise SystemExit(f"{dataset}: not prepared after {max_hours} h; run cluster/prepare.py dataset={dataset}")
        if minutes % 30 == 0:  # at the start, then every half hour
            print(f"{dataset}: waiting for cluster/prepare.py ({marker} missing, {minutes} min so far)", flush=True)
        time.sleep(60)
        minutes += 1
    if minutes:
        print(f"{dataset}: prepared after {minutes} min of waiting", flush=True)


def stage(datasets_dir: str | Path, dataset: str, mode: str, fold_caches: bool) -> Path:
    """Copy one dataset to the node-local disk ($TMPDIR) and return the datasets folder to read from there.

    The shared file system is slow for the many small reads of training; the node-local SSD is not. Copied: the
    download, the parsed sessions and the windows, whose hashes stay valid, so nothing is downloaded or recomputed.
    Not copied by default: the fold caches (`samples`, per seed, up to tens of GB), which the task rebuilds on the
    local disk. mode: "auto" stages inside Slurm jobs only, "true" whenever $TMPDIR is set, "false" never. Falls
    back to the shared copy if the local disk is too small. The local copy disappears with the job.
    """
    src_root = Path(datasets_dir)
    tmp = os.environ.get("TMPDIR")
    if mode == "false" or not tmp or (mode == "auto" and "SLURM_JOB_ID" not in os.environ):
        return src_root
    src, dst_root = src_root / dataset, Path(tmp) / "micro-har" / "datasets"
    skip = {"samples"} if not fold_caches else set()
    # Everything else is copied as it is, with its modification times: whar-datasets fingerprints the extracted
    # files by name, size and mtime, and a different listing would make it extract, parse and window again.
    ignore = lambda d, names: [n for n in names if n in skip or n.startswith((".lock", "._.lock"))]  # noqa: E731
    size = sum(f.stat().st_size for f in src.rglob("*") if f.is_file()
               and not any(part in skip for part in f.relative_to(src).parts))
    free = shutil.disk_usage(tmp).free
    if size > 0.9 * free:
        print(f"stage: {dataset} needs {size / 1e9:.1f} GB, {tmp} has {free / 1e9:.1f} GB free; reading from "
              f"{src_root}", flush=True)
        return src_root
    start = time.time()
    shutil.copytree(src, dst_root / dataset, ignore=ignore, dirs_exist_ok=True)
    print(f"stage: copied {dataset} ({size / 1e9:.1f} GB{'' if fold_caches else ', without fold caches'}) to "
          f"{dst_root} in {time.time() - start:.0f} s", flush=True)
    return dst_root


def use_slurm_cpus() -> None:
    """Use the CPUs Slurm granted, not every core of the node (torch and scikit-learn default to all)."""
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpus:
        torch.set_num_threads(int(cpus))
        os.environ.setdefault("LOKY_MAX_CPU_COUNT", cpus)  # the random forest's n_jobs=-1
