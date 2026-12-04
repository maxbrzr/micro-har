"""Pack the results that are too large for git into archives for a data release (e.g. Zenodo).

    uv run python scripts/pack_release.py                # writes release/*.tar.gz
    uv run python scripts/pack_release.py --checkpoints  # also the checkpoints of the paper's MicroHAR variants

Archives (paths inside mirror the repository, so unpacking at the repo root restores them where the scripts look):
  results.tar.gz      runs/*/result.json and train.log of every run
  board.tar.gz        mcu/tflm_results/main: per-model board results (experiments/), peak_tensors.csv, and per
                      deployment the int8 model, export and device metadata (no firmware builds or calibration data)
  checkpoints.tar.gz  runs/<paper models>/model_split_*.pt (optional)

Text files are cleaned while packing: absolute paths of this machine become <repo> / <home>, the debug probe's serial
number is dropped.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_models import FAST_SPEC, MAIN_SPEC  # noqa: E402

HOME = str(Path.home())
ARTIFACT_FILES = ("model.tflite", "export.json", "device_result.json", "build_metadata.json", "host_tflm.json")


def clean(text: str) -> str:
    text = text.replace(str(ROOT), "<repo>").replace(HOME, "<home>")
    # the repository was checked out under its old name; any leftover absolute path is reduced the same way
    return re.sub(r"<home>/projects/[^/\"'\s]+", "<repo>", text)


def clean_json(text: str) -> str:
    data = json.loads(text)
    if isinstance(data, dict):
        data.pop("probe_serial", None)
    return clean(json.dumps(data, indent=1))


def add(tar: tarfile.TarFile, path: Path) -> None:
    arc = path.relative_to(ROOT).as_posix()
    if path.suffix in (".json", ".log", ".csv", ".txt"):
        text = path.read_text(errors="replace")
        data = (clean_json(text) if path.suffix == ".json" else clean(text)).encode()
        info = tarfile.TarInfo(arc)
        info.size, info.mtime = len(data), int(path.stat().st_mtime)
        tar.addfile(info, io.BytesIO(data))
    else:
        tar.add(path, arc, recursive=False)


def pack(out: Path, files: list[Path]) -> None:
    with tarfile.open(out, "w:gz") as tar:
        for f in sorted(files):
            add(tar, f)
    print(f"{out.relative_to(ROOT)}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "release")
    ap.add_argument("--checkpoints", action="store_true", help="also pack checkpoints of the paper's MicroHAR models")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)

    runs = ROOT / "runs"
    pack(a.out / "results.tar.gz", [f for d in runs.iterdir() if (d / "result.json").exists()
                                    for f in (d / "result.json", d / "train.log") if f.exists()])

    main_dir = ROOT / "mcu" / "tflm_results" / "main"
    board = list((main_dir / "experiments").rglob("*.json")) + [main_dir / "peak_tensors.csv"]
    board += [f for f in (main_dir / "artifacts").rglob("*") if f.name in ARTIFACT_FILES]
    pack(a.out / "board.tar.gz", [f for f in board if f.exists()])

    if a.checkpoints:
        prefixes = tuple(f"{m}_" for m in (MAIN_SPEC, FAST_SPEC))
        pack(a.out / "checkpoints.tar.gz", [f for d in runs.iterdir() if d.name.startswith(prefixes)
                                            for f in d.glob("model_split_*.pt")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
