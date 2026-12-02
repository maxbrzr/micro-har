"""Int8 post-training quantization: macro-F1 of every trained fold model after quantization (findings 11.11).

For each dataset, seed, and fold, this loads the fold's data as training did (WharData, same seed and folds), takes
CALIBRATION training windows for calibration, and hands the fold's models to mcu/ptq/worker.py in HARena's litert
environment, which exports, quantizes, and runs them on the test windows. The random forest is quantized here with
the same recipe (int8 input, integer features requantized to int8, int8 thresholds, uint8 leaves, calibrated on the
same windows, nano_har.baselines.random_forest.quantize_forest). Writes one JSON per model, dataset, seed, and fold:

    mcu/ptq_results/<model>/<dataset>_seed<s>_fold<i>.json
        int8 and float test confusion matrices by subject, agreement, and whether the float predictions here
        reproduce the run's own test confusion (a check that data and weights are the ones of training)

Existing files are skipped, so the run resumes. Score with mcu/ptq/score.py.

    uv run python mcu/ptq/run.py --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" \
        --datasets hapt --seeds 0 --folds 0 --models micro-har liteway-light cnn-har      (pilot)
    uv run python mcu/ptq/run.py --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets" --jobs 4  (everything)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

NANO_HAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NANO_HAR / "src"))

from nano_har.baselines.random_forest import (minimal_features, predict_flat_batch, predict_int8,  # noqa: E402
                                             quantize_forest)
from nano_har.benchmark import DATASETS  # noqa: E402
from nano_har.data import WharData  # noqa: E402

OUT = NANO_HAR / "mcu" / "ptq_results"
WORKER = Path(__file__).resolve().parent / "worker.py"
LITERT = NANO_HAR.parent / "harena-benchmarking" / "MCUBenchmarkTFLITE" / ".venv-litert" / "bin" / "python"
NEURAL = ("micro-har", "liteway-light", "liteway", "tinierhar", "tinyhar", "mlp-har", "cnn-har")
MODELS = NEURAL + ("random-forest",)
CALIBRATION = 256  # training windows per fold, drawn at random with a fixed seed


def by_subject(subjects: np.ndarray, y: np.ndarray, p: np.ndarray, k: int) -> dict[str, list]:
    cms = {}
    for s in np.unique(subjects):
        m = subjects == s
        cms[str(s)] = np.bincount(y[m] * k + p[m], minlength=k * k).reshape(k, k).tolist()
    return cms


def fold_data(data: WharData, split, seed: int, index: int, n_cal: int = CALIBRATION) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loaders, _ = data.fold(split, 256)
    xs, ys = zip(*((x.numpy(), y.numpy()) for y, x in loaders["test"]))
    x, y = np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.int64)
    # Calibration from the training set of this fold (never the test subjects), reproducible per seed and fold.
    torch.manual_seed(1000 * seed + index)
    cal, n = [], 0
    for _, xb in loaders["train"]:
        cal.append(xb.numpy())
        n += len(xb)
        if n >= n_cal:
            break
    return np.concatenate(cal)[:n_cal].astype(np.float32), x, y, np.asarray(data.test_subjects(split))


def run_dataset(ds_id: str, seed: int, models: list[str], folds: list[int] | None, datasets_dir: str,
                litert: Path, out: Path = OUT, n_cal: int = CALIBRATION) -> list[str]:
    ds = next(d for d in DATASETS if d.id == ds_id)
    runs = {m: NANO_HAR / "runs" / f"{m}_{ds_id}_seed{seed}_window3s" for m in models}
    cfg = json.loads((runs[models[0]] / "result.json").read_text())["config"]
    data = WharData(ds_id, datasets_dir, cfg["window_time"], cfg["seed"], cfg["num_folds"], cfg["val_fraction"])
    # Runs trained on another download with other subject ids (MHEALTH, findings 11.15) get the data with their ids.
    groups: dict[str, list[str]] = {}
    for m in models:
        groups.setdefault(json.dumps(subject_map(data.subject_counts(), runs[m])), []).append(m)
    if len(groups) > 1 or next(iter(groups)) != "null":
        done = []
        for key, group in groups.items():
            mapping = json.loads(key)
            if mapping:
                print(f"  {ds_id} seed {seed}: subject ids of {', '.join(group)} remapped {mapping}", flush=True)
            sub = WharData(ds_id, datasets_dir, cfg["window_time"], cfg["seed"], cfg["num_folds"], cfg["val_fraction"],
                           subject_map=mapping) if mapping else data
            done += run_folds(ds, ds_id, seed, group, folds, sub, runs, litert, out, n_cal)
        return done
    return run_folds(ds, ds_id, seed, models, folds, data, runs, litert, out, n_cal)


def subject_map(counts: dict[str, int], run: Path) -> dict[str, str] | None:
    """Ids of this download -> ids of the run's download, matched by windows per subject (None: the same ids)."""
    theirs: dict[str, int] = {}
    for s in json.loads((run / "result.json").read_text())["splits"]:
        for k, cm in s["test_confusion_by_subject"].items():
            theirs[k] = theirs.get(k, 0) + int(np.sum(cm))
    if theirs == counts:
        return None
    by_count = {c: k for k, c in theirs.items()}
    if sorted(theirs.values()) != sorted(counts.values()) or len(by_count) != len(theirs):
        raise SystemExit(f"{run}: subjects differ from the data and cannot be matched by window counts")
    return {k: by_count[c] for k, c in counts.items() if by_count[c] != k}


def run_folds(ds, ds_id: str, seed: int, models: list[str], folds: list[int] | None, data: WharData, runs: dict,
              litert: Path, out: Path, n_cal: int) -> list[str]:
    done = []
    for index, split in enumerate(data.splits):
        if folds is not None and index not in folds:
            continue
        outs = {m: out / m / f"{ds_id}_seed{seed}_fold{index}.json" for m in models}
        todo = [m for m in models if not outs[m].exists()]
        if not todo:
            continue
        start = time.perf_counter()
        cal, x, y, subjects = fold_data(data, split, seed, index, n_cal)
        reference = {m: next(s for s in json.loads((runs[m] / "result.json").read_text())["splits"]
                             if s["split"] == index)["test_confusion_by_subject"] for m in todo}
        results = {}
        if "random-forest" in todo:
            path = runs["random-forest"] / f"model_split_{index}.pt"
            flat = torch.load(path).get("_extra_state") if path.exists() else None
            if flat is None:  # some seed-0 forests were trained before the trees were saved
                print(f"  SKIPPED random-forest {ds_id} seed {seed} fold {index}: no saved trees", flush=True)
            else:
                # int8 as the networks: input, features, and thresholds int8, leaves uint8, calibrated on `cal`
                t0 = time.perf_counter()
                feats = minimal_features(x).astype(np.float32)
                qp = quantize_forest(flat, cal)
                results["random-forest"] = dict(float=predict_flat_batch(flat, feats), int8=predict_int8(flat, qp, x),
                                                leaves_only=predict_flat_batch(flat, feats, quantized=True),
                                                times={"total": time.perf_counter() - t0}, int8_bytes=None)
        neural = [m for m in todo if m in NEURAL or m.startswith("micro-har+")]
        if neural:
            with tempfile.TemporaryDirectory(prefix="ptq_") as job:
                job = Path(job)
                np.savez(job / "data.npz", calibration=cal, test=x)
                (job / "jobs.json").write_text(json.dumps([
                    dict(model=m, checkpoint=str(runs[m] / f"model_split_{index}.pt"), T=ds.T, D=ds.C, K=ds.K)
                    for m in neural]))
                env = {**os.environ, "PYTHONPATH": str(NANO_HAR / "src")}
                proc = subprocess.run([str(litert), str(WORKER), str(job)], env=env, capture_output=True, text=True)
                for m in neural:
                    if not (job / f"{m}.npz").exists():
                        print(f"  FAILED {m} {ds_id} seed {seed} fold {index} (exit {proc.returncode}):\n"
                              + "\n".join(l for l in proc.stderr.splitlines() if "FAILED" in l or "Error" in l)[-2000:],
                              flush=True)
                        continue
                    r = np.load(job / f"{m}.npz")
                    results[m] = dict(float=r["float"], int8=r["int8"], times=json.loads(str(r["times"])),
                                      int8_bytes=int(r["int8_bytes"]), fp32_tflite_agree=float(r["fp32_tflite_agree"]))
        for m, r in results.items():
            float_cm = by_subject(subjects, y, r["float"], ds.K)
            record = dict(model=m, dataset=ds_id, seed=seed, fold=index, windows=len(y), calibration=len(cal),
                          agree=float(np.mean(r["float"] == r["int8"])),
                          float_matches_run=float_cm == reference[m],
                          float_vs_run_windows=int(sum(np.abs(np.asarray(float_cm[s]) - np.asarray(reference[m][s])).sum()
                                                       for s in float_cm) // 2),
                          int8_bytes=r["int8_bytes"], times=r["times"], fp32_tflite_agree=r.get("fp32_tflite_agree"),
                          float_confusion_by_subject=float_cm,
                          int8_confusion_by_subject=by_subject(subjects, y, r["int8"], ds.K))
            if "leaves_only" in r:  # the earlier forest quantization (uint8 leaves, float features and thresholds)
                record["leaves_only_agree"] = float(np.mean(r["float"] == r["leaves_only"]))
            outs[m].parent.mkdir(parents=True, exist_ok=True)
            outs[m].write_text(json.dumps(record) + "\n")
            done.append(f"{m} {ds_id} seed {seed} fold {index}: agree {record['agree']:.4f}, "
                        f"fp32 TFLite agree {record['fp32_tflite_agree']}, float = run: {record['float_matches_run']}")
        print(f"{ds_id} seed {seed} fold {index}: {time.perf_counter() - start:.0f} s", flush=True)
        for line in done[-len(results):]:
            print("  " + line, flush=True)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    help="also micro-har+<options>, e.g. micro-har+virtual_sensors=4")
    ap.add_argument("--datasets", nargs="+", default=[d.id for d in DATASETS])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", nargs="+", type=int, help="only these folds (pilot)")
    ap.add_argument("--jobs", type=int, default=1, help="datasets x seeds in parallel")
    ap.add_argument("--litert-python", type=Path, default=LITERT)
    ap.add_argument("--calibration", type=int, default=CALIBRATION, help="training windows for calibration")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    tasks = [(d, s) for d in args.datasets for s in args.seeds]
    if args.jobs == 1:
        for d, s in tasks:
            run_dataset(d, s, args.models, args.folds, args.datasets_dir, args.litert_python, args.out, args.calibration)
        return
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(run_dataset, d, s, args.models, args.folds, args.datasets_dir, args.litert_python,
                               args.out, args.calibration): (d, s)
                   for d, s in tasks}
        for f in as_completed(futures):
            d, s = futures[f]
            try:
                f.result()
            except Exception as e:  # keep the other datasets running, report at the end
                print(f"FAILED {d} seed {s}: {e}", flush=True)


if __name__ == "__main__":
    main()
