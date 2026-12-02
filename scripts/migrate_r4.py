"""One-off migration for the r = 4 cap (findings 14.6): MicroHAR's fusion width is now at most 4.

On the 7 datasets with >= 16 channels, every micro-har run without an explicit virtual_sensors was trained with the
old automatic r = 8. Those runs (and their board and PTQ results) get "virtual_sensors=8" added to their name, so
their name builds the trained architecture again; "micro-har+virtual_sensors=4" becomes plain "micro-har".
Moves only (no deletion). Writes a manifest of every move to docs/migrate_r4_manifest.json.

    uv run python scripts/migrate_r4.py            (dry run)
    uv run python scripts/migrate_r4.py --apply
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("dsads", "mhealth", "motion_sense", "pamap2", "sad", "uma_fall", "up_fall")
TFLM = ROOT / "mcu" / "tflm_results" / "main"
PTQ = ROOT / "mcu" / "ptq_results"


def renamed(model: str) -> str | None:
    """New name of a micro-har spec trained on a >= 16-channel dataset, or None if it keeps its name."""
    if model == "micro-har+virtual_sensors=4":
        return "micro-har"
    if model != "micro-har" and not model.startswith("micro-har+"):
        return None
    options = dict(o.split("=") for o in model.partition("+")[2].split(",") if o)
    if "virtual_sensors" in options:
        return None
    options["virtual_sensors"] = "8"
    return "micro-har+" + ",".join(f"{k}={v}" for k, v in sorted(options.items()))


def base_of(path: Path) -> str:
    return path.parent.parent.name


def plan(runs_only: bool = False) -> list[tuple[Path, Path]]:
    moves = []
    pattern = re.compile(rf"^(micro-har(?:\+.*?)?)_({'|'.join(DATASETS)})_(seed\d+_window3s)$")
    for run in sorted((ROOT / "runs").iterdir()):
        m = pattern.match(run.name)
        if m and (new := renamed(m[1])):
            moves.append((run, run.parent / f"{new}_{m[2]}_{m[3]}"))
    for base in () if runs_only else (TFLM / "experiments", TFLM / "artifacts", PTQ):
        for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            if not (new := renamed(model_dir.name)):
                continue
            for entry in sorted(model_dir.iterdir()):
                ds = entry.name.split(".")[0] if base.name != "ptq_results" else entry.name.split("_seed")[0]
                if ds in DATASETS:
                    moves.append((entry, base / new / entry.name))
    return moves


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--runs-only", action="store_true",
                    help="second pass over runs/ only (the first pass missed options with underscores)")
    a = ap.parse_args()
    moves = plan(a.runs_only)
    # Two passes through a temporary name, since r = 4 moves into the place the r = 8 results leave.
    temp = [(src, src.with_name(src.name + ".migrating")) for src, _ in moves]
    for (src, dst), (_, tmp) in zip(moves, temp):
        print(f"{src.relative_to(ROOT)}  ->  {dst.relative_to(ROOT)}")
    print(f"{len(moves)} moves")
    if not a.apply:
        return
    for src, tmp in temp:
        src.rename(tmp)
    for (src, dst), (_, tmp) in zip(moves, temp):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise FileExistsError(dst)
        tmp.rename(dst)
        result = dst / "result.json"
        if result.is_file():
            data = json.loads(result.read_text())
            data["config"]["model"] = dst.name.split("_" + data["config"]["dataset"] + "_")[0]
            result.write_text(json.dumps(data, indent=2) + "\n")
        elif dst.suffix == ".json":  # board and PTQ records name their model
            data = json.loads(dst.read_text())
            if "model" in data:
                data["model"] = dst.parent.name
                dst.write_text(json.dumps(data, indent=2 if base_of(dst) == "experiments" else None) + "\n")
    for base in (TFLM / "experiments", TFLM / "artifacts", PTQ):
        for d in base.iterdir():
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    manifest = ROOT / "docs" / "migrate_r4_manifest.json"
    earlier = json.loads(manifest.read_text()) if manifest.exists() else []
    manifest.write_text(json.dumps(earlier + [[str(s.relative_to(ROOT)), str(d.relative_to(ROOT))] for s, d in moves], indent=1) + "\n")


if __name__ == "__main__":
    main()
