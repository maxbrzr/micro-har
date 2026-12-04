"""Train NanoHAR and LITEWAY-Light on every paper dataset with little free disk space.

For one dataset at a time: download and preprocess it (or reuse it from --datasets-dir) and train the models on every
seed. Datasets are kept, so later runs reuse them; --delete-datasets removes each one after its runs, for little free
disk space. The per-fold sample caches (one normalized copy of the windows per fold) are removed after each seed,
because the next seed has different folds and would not reuse them; --keep-caches keeps them.

Runs that are already complete are skipped, and a dataset whose runs are all complete is not downloaded.
If a run fails or the script is interrupted, the dataset is kept, so rerunning continues where it stopped
(finished folds are resumed).

    uv run python scripts/run_paper_datasets.py                     # all 16 datasets, smallest first
    uv run python scripts/run_paper_datasets.py --only w_har dsads  # some of them
    uv run python scripts/run_paper_datasets.py --dry-run           # show what would run
    uv run python scripts/run_paper_datasets.py --models micro-har liteway-light --only wear harmes  # extension
    uv run python scripts/run_paper_datasets.py --models "nano-har+view_pool=mixed" --seeds 0 --only uci_har  # ablation
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from micro_har.benchmark import DATASETS, EXTRA_DATASETS, MODELS, SEEDS
from micro_har.registry import canonical_model
from micro_har.train import run_name


def remove(path: Path, attempts: int = 5) -> None:
    """shutil.rmtree that tolerates entries vanishing underneath it. On exFAT (the external SSD), macOS can list a
    file of a large directory that is already gone while the directory is being deleted, so retry until it is."""
    def skip_missing(func, p, exc):
        if not isinstance(exc, FileNotFoundError):
            raise exc
    for _ in range(attempts):
        shutil.rmtree(path, onexc=skip_missing)
        if not path.exists():
            return
    raise OSError(f"could not remove {path}")

WINDOW_TIME = 3.0


def complete(runs_dir: Path, model: str, dataset: str, seed: int) -> bool:
    path = runs_dir / run_name(model, dataset, seed, WINDOW_TIME) / "result.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return result["completed"] == result["n_splits"]


def size(path: Path) -> str:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0
    return f"{total / 1e9:.2f} GB"


def train(model: str, dataset: str, seed: int, datasets_dir: Path, runs_dir: Path, extra: list[str]) -> bool:
    cmd = [sys.executable, "-c", "import sys; from micro_har.cli import main; sys.exit(main())",
           "--model", model, "--dataset", dataset, "--seed", str(seed),
           "--window-time", f"{WINDOW_TIME:g}", "--datasets-dir", str(datasets_dir), "--output-dir", str(runs_dir), *extra]
    print(f"\n=== {dataset}  {model}  seed {seed}  ({time.strftime('%H:%M')})", flush=True)
    return subprocess.run(cmd).returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--only", nargs="+", help="dataset ids to run, in this order (default: all paper datasets, smallest first)")
    ap.add_argument("--delete-datasets", action="store_true", help="delete each dataset after its runs (default: keep)")
    ap.add_argument("--keep-caches", "--keep", action="store_true", help="also keep the per-fold sample caches")
    ap.add_argument("--dry-run", action="store_true", help="only list the runs that are missing")
    ap.add_argument("--models", nargs="+", default=MODELS, help="model specs, e.g. nano-har+view_pool=mixed")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--train-args", default="", help="extra micro-har-train arguments, e.g. \"--epochs 1\" for a smoke test")
    args = ap.parse_args()
    args.models = [canonical_model(m) for m in args.models]  # same folder names as the training CLI

    known = {d.id for d in DATASETS + EXTRA_DATASETS}
    if args.only and (unknown := set(args.only) - known):
        ap.error(f"unknown datasets: {', '.join(sorted(unknown))}; choose from {', '.join(sorted(known))}")
    if args.only:  # the order given on the command line
        by_id = {d.id: d for d in DATASETS + EXTRA_DATASETS}
        datasets = [by_id[i] for i in dict.fromkeys(args.only)]
    else:  # smallest input first (time steps x channels), so many datasets finish early
        datasets = sorted(DATASETS, key=lambda d: d.T * d.C)

    failed: list[str] = []
    for ds in datasets:
        try:
            if not run_dataset(ds, args):
                failed.append(ds.id)
        except Exception as exc:  # an error of this script itself must not stop the night's other datasets
            failed.append(ds.id)
            print(f"{ds.id}: unexpected error ({type(exc).__name__}: {exc}), moving on to the next dataset")

    if failed:
        print(f"\nfailed: {', '.join(failed)}. Rerun the script to continue them.")
        return 1
    print("\ndry run, nothing trained" if args.dry_run else "\nall requested datasets are complete")
    return 0


def run_dataset(ds, args) -> bool:
    """Train every missing run of one dataset, then delete it. False if any run failed."""
    todo = [(m, s) for s in args.seeds for m in args.models if not complete(args.runs_dir, m, ds.id, s)]
    if not todo:
        print(f"{ds.id}: all runs complete, skipping")
        return True
    print(f"{ds.id}: {len(todo)} runs missing: " + ", ".join(f"{m} seed {s}" for m, s in todo))
    if args.dry_run:
        return True

    dataset_dir = args.datasets_dir / ds.id
    samples_dir = dataset_dir / f"window_{WINDOW_TIME:g}" / ds.id / "samples"
    failed_runs = []
    for seed in args.seeds:
        for model in args.models:
            if (model, seed) in todo:
                if not train(model, ds.id, seed, args.datasets_dir, args.runs_dir, shlex.split(args.train_args)):
                    failed_runs.append(f"{model} seed {seed}")
                    print(f"{ds.id}: {model} seed {seed} failed, continuing with the next run")
        if samples_dir.exists() and not args.keep_caches:  # fold caches of this seed; the next seed builds its own
            print(f"{ds.id}: removing fold caches of seed {seed} ({size(samples_dir)})")
            remove(samples_dir)

    if failed_runs:
        print(f"{ds.id}: failed runs: {', '.join(failed_runs)}; keeping {dataset_dir} for a retry")
        return False
    if not args.delete_datasets:
        print(f"{ds.id}: done, keeping {dataset_dir} ({size(dataset_dir)})")
    elif dataset_dir.exists():
        print(f"{ds.id}: done, deleting {dataset_dir} ({size(dataset_dir)})")
        remove(dataset_dir)
    return True


if __name__ == "__main__":
    sys.exit(main())
