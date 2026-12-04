"""The two MicroHAR variants of the paper and the run names behind them (findings 14.14).

MicroHAR (MAIN) has full k x 1 convolutions in the mixing blocks; MicroHAR-Fast (FAST) has depthwise-separable ones.
Both have a ReLU after Stem 1. Until every run, board deployment and PTQ result of a ReLU variant exists, the
linear-stem model trained before the switch stands in for it (STAND_IN); the generators print which one they use.
Variable keys keep their tags: mh = MicroHAR-Fast, full = MicroHAR.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_SPEC = "micro-har+full_mix=true,stem1_linear=false"
FAST_SPEC = "micro-har+stem1_linear=false"
STAND_IN = {MAIN_SPEC: "micro-har+full_mix=true", FAST_SPEC: "micro-har"}
SEEDS = (0, 1, 2)


def complete(model: str) -> list[str]:
    """What is missing for a model: runs, board deployments, PTQ rows (empty when complete)."""
    from micro_har.benchmark import DATASETS
    from micro_har.train import run_name

    missing = []
    for ds in DATASETS:
        if not all((ROOT / "runs" / run_name(model, ds.id, s, 3.0) / "result.json").exists() for s in SEEDS):
            missing.append(f"runs {ds.id}")
        if not (ROOT / "mcu" / "tflm_results" / "main" / "experiments" / model / f"{ds.id}.json").exists():
            missing.append(f"board {ds.id}")
    ptq = ROOT / "mcu" / "results" / "ptq.csv"
    done = {r["dataset"] for r in csv.DictReader(ptq.open()) if r["model"] == model} if ptq.exists() else set()
    missing += [f"ptq {ds.id}" for ds in DATASETS if ds.id not in done]
    return missing


def resolve(spec: str) -> str:
    missing = complete(spec)
    if missing:
        print(f"paper_models: {spec} incomplete ({len(missing)} missing, e.g. {missing[0]}), "
              f"using stand-in {STAND_IN[spec]}")
        return STAND_IN[spec]
    return spec


MAIN = resolve(MAIN_SPEC)
FAST = resolve(FAST_SPEC)
NAMES = {MAIN: "MicroHAR", FAST: "MicroHAR-Fast"}
