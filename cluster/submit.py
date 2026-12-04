"""Submit the training sweep with the Slurm request that starts soonest, optionally again until every run is done.

    uv run --group cluster python cluster/submit.py              # pick the best option, submit once, wait for it
    uv run --group cluster python cluster/submit.py --loop       # ... and resubmit after each round (run in tmux)
    uv run --group cluster python cluster/submit.py --dry-run    # only show the options and what would be submitted
    uv run --group cluster python cluster/submit.py -- "models=[micro-har]" "seeds=[0]"   # extra train.py overrides

1. Datasets: those of the paper (largest first, or --datasets) with at least one unfinished run of the models and
   seeds in cluster/config/train.yaml (or the overrides after --).
2. Options: the `gpu` and `gpu_alt` launchers of this cluster's profile (cluster/clusters.yaml), each with time
   limits from the profile's maximum down to 4 h. Slurm's `sbatch --test-only` says when each would start; shorter
   jobs often start much earlier, because Slurm fits them into gaps before reserved jobs (backfill).
3. Choice: the earliest start; among options that start within --slack minutes of it, the longest time limit, then
   `gpu` before `gpu_alt`. Both are ample for these models. Shorter limits cost only resubmissions, which --loop does:
   an interrupted task resumes at its next fold.
4. Submit: cluster/train.py --multirun with that launcher and time limit. Hydra waits until the tasks have ended.
   With --loop the script then starts over at 1, until no dataset has unfinished runs.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import cluster_name, load_env  # noqa: E402  (load_env also ran on import)

from micro_har.benchmark import DATASETS  # noqa: E402
from micro_har.registry import canonical_model  # noqa: E402
from micro_har.train import run_name  # noqa: E402

TIME_LIMITS_H = [72, 48, 24, 12, 8, 4]


def train_config(overrides: list[str]):
    """cluster/config/train.yaml with the extra overrides applied (only plain key=value overrides matter here)."""
    cfg = OmegaConf.load(HERE / "config" / "train.yaml")
    for o in overrides:
        if "=" in o and not o.startswith(("hydra", "+", "~")):
            key, value = o.split("=", 1)
            OmegaConf.update(cfg, key, yaml.safe_load(value), merge=False)
    return cfg


def unfinished(cfg, datasets: list[str]) -> list[str]:
    """Datasets with at least one run (model x seed) that is missing or has unfinished folds."""
    runs_dir = Path(str(cfg.paths.runs_dir))  # resolves ${oc.env:MICRO_HAR_ROOT,.}
    if not runs_dir.is_absolute():
        runs_dir = HERE.parent / runs_dir  # train.py runs from the repository folder
    models = [canonical_model(str(m)) for m in cfg.models]

    def done(model: str, ds: str, seed: int) -> bool:
        path = runs_dir / run_name(model, ds, seed, float(cfg.train.window_time)) / "result.json"
        if not path.exists():
            return False
        r = json.loads(path.read_text())
        return r["completed"] == r["n_splits"]

    return [ds for ds in datasets if not all(done(m, ds, int(s)) for m in models for s in cfg.seeds)]


def start_time(p: dict, minutes: int) -> datetime | None:
    """When Slurm would start one task with these resources (sbatch --test-only submits nothing)."""
    cmd = ["sbatch", "--test-only", "-p", p["partition"], "-c", str(p["cpus_per_task"]), f"--mem={p['mem_gb']}G",
           f"--time={minutes}", "--wrap=hostname"]
    if p.get("gres"):
        cmd.insert(2, f"--gres={p['gres']}")
    out = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", out.stdout + out.stderr)
    if not m:
        print(f"  {' '.join(cmd[2:7])} {minutes // 60} h: {(out.stderr or out.stdout).strip() or 'no answer'}")
        return None
    return datetime.fromisoformat(m.group(1))


def best_option(profile: dict, slack_min: float):
    options = []
    for rank, launcher in enumerate(("gpu", "gpu_alt")):
        p = profile[launcher]
        for hours in TIME_LIMITS_H:
            if hours * 60 > p["timeout_min"]:
                continue
            start = start_time(p, hours * 60)
            if start:
                options.append((start, -hours, rank, launcher, hours))
                print(f"  {launcher:8s} {p['partition']:12s} {p.get('gres') or '-':14s} {hours:3d} h: starts {start:%a %d %b %H:%M}")
    if not options:
        raise SystemExit("sbatch --test-only gave no start time for any option")
    earliest = min(o[0] for o in options)
    close = [o for o in options if (o[0] - earliest).total_seconds() <= slack_min * 60]
    _, _, _, launcher, hours = min(close, key=lambda o: (o[1], o[2]))  # the longest limit, then gpu before gpu_alt
    return launcher, hours, earliest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", help="comma-separated ids (default: the paper's 16, largest first)")
    ap.add_argument("--loop", action="store_true", help="resubmit after each round until all runs are done")
    ap.add_argument("--dry-run", action="store_true", help="show the options and the command, submit nothing")
    ap.add_argument("--slack", type=float, default=30, help="minutes by which a longer or better option may start later")
    ap.add_argument("--max-rounds", type=int, default=30, help="with --loop: stop after this many rounds")
    ap.add_argument("overrides", nargs="*", help="after --: extra cluster/train.py overrides, e.g. \"seeds=[0]\"")
    args = ap.parse_args()
    load_env()
    profiles = yaml.safe_load((HERE / "clusters.yaml").read_text())
    name = cluster_name()
    datasets = (args.datasets.split(",") if args.datasets
                else [d.id for d in sorted(DATASETS, key=lambda d: d.T * d.C, reverse=True)])
    cfg = train_config(args.overrides)
    round_ = 0
    while round_ < args.max_rounds:
        round_ += 1
        todo = unfinished(cfg, datasets)
        if not todo:
            print("all runs are complete")
            return 0
        print(f"\nround {round_} on {name}: {len(todo)} datasets with unfinished runs: {', '.join(todo)}")
        launcher, hours, start = best_option(profiles[name], args.slack)
        cmd = [sys.executable, str(HERE / "train.py"), "--multirun", f"hydra/launcher={launcher}",
               f"hydra.launcher.timeout_min={hours * 60}", f"dataset={','.join(todo)}", *args.overrides]
        print(f"choice: {launcher} with {hours} h, first task starts about {start:%a %d %b %H:%M}")
        print("$ " + " ".join(cmd[1:]))
        if args.dry_run:
            return 0
        result = subprocess.run(cmd, cwd=HERE.parent)
        if not args.loop:
            return result.returncode
        if result.returncode != 0:
            print(f"round {round_}: some tasks failed (see the logs); waiting 5 min, then the next round")
            time.sleep(300)
    print(f"stopped after {args.max_rounds} rounds with unfinished runs; check the task logs")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
