"""Ablation table and numbers for the MicroHAR paper (Sec. 7).

Each variant changes one component and was trained with three seeds on every dataset it applies to. Per dataset,
macro-F1 is pooled over the subjects of a run and averaged over the seeds, as in paper_results.py.

Every variant is compared with MicroHAR (full mixing convolutions, ReLU after Stem 1, scripts/paper_models.py) once
its runs and MicroHAR's are complete. Until then it falls back to the same change on MicroHAR-Fast's stand-in, the
linear-stem depthwise-separable model the ablations were first trained on (findings 14.12, 14.14), and its keys
abl/<tag>/base say which model the row is on. The mixing row is MicroHAR-Fast against MicroHAR. The fusion width
(r = 8) is compared on the wide datasets (C >= 16) only.

Costs: parameters and MACs (Conv2d and Linear layers) of the built models; latency, peak RAM (used tensor arena), and flash of the full TFLM
deployments on the nRF5340 (mcu/tflm_results/main), both as geometric means of the ratio to the reference. Per activity group: per-class F1
(pooled confusion, mean over seeds), grouped as in paper_activity.py.

    uv run python scripts/paper_ablation.py --paper-dir ../NanoHAR

Writes <paper>/tables/ablation.tex and <paper>/variables-ablation.tex. A variant without finished runs on all of
its datasets is left out of the table and gets no numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paper_models import FAST, FAST_SPEC, MAIN, MAIN_SPEC, STAND_IN  # noqa: E402
from paper_activity import FALLS, GROUPS, class_f1, class_names, group_of, norm  # noqa: E402

from micro_har.benchmark import DATASETS  # noqa: E402
from micro_har.evaluate import load_run  # noqa: E402
from micro_har.metrics import macro_f1  # noqa: E402
from micro_har.model import count_parameters  # noqa: E402
from micro_har.registry import build_model  # noqa: E402

import torch  # noqa: E402


def count_macs(model: torch.nn.Module, T: int, C: int) -> int:
    """MACs of one window: Conv2d and Linear layers, counted with forward hooks on a dummy input."""
    total = 0

    def hook(m, _inp, out):
        nonlocal total
        if isinstance(m, torch.nn.Conv2d):
            total += out[0].numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            total += out[0].numel() * m.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, T, C))
    for h in handles:
        h.remove()
    return total
from micro_har.train import run_name  # noqa: E402

TFLM = ROOT / "mcu" / "tflm_results" / "main" / "experiments"
WIDE = {"dsads", "mhealth", "motion_sense", "pamap2", "sad", "uma_fall", "up_fall"}  # C >= 16, where r = 8 applies
SEEDS = (0, 1, 2)
NOISY = "w_har"  # the one dataset where variants gain markedly, with a wide seed spread (findings 14.8); also reported without it

# tag, table label, option (added to the base model), section ("signal" or "hardware"), in the table?
VARIANTS = [
    ("short", "Short view only", "multi_scale=false,n_mix=1", "signal", True),
    ("long", "Long view only", "multi_scale=false", "signal", True),
    ("mixing", "Separable mixing", None, "hardware", True),
    ("attention", "Attention pooling", "view_pool=attention", "hardware", True),
    ("r8", r"$r = 8$ for $C \geq 16$", "virtual_sensors=8", "hardware", True),
]
GROUP_TAG = dict(zip(GROUPS, ("static", "periodic", "brief")))


def spec(options: str) -> str:
    """Canonical run name: options sorted by key."""
    parts = sorted(o for o in options.split(",") if o)
    return "micro-har+" + ",".join(parts) if parts else "micro-har"


def with_options(base: str, options: str) -> str:
    """Base model name plus options, canonical (options sorted by key)."""
    parts = base.split("+", 1)[1].split(",") if "+" in base else []
    return spec(",".join(parts + options.split(",")))


def complete_runs(model: str) -> bool:
    return all(f1(model, ds.id) is not None for ds in DATASETS)


def pair(tag: str, option: str | None, dataset: str) -> tuple[str, str, str] | None:
    """(variant, reference, base name) on one dataset, or None if the variant does not apply."""
    if tag == "mixing":
        return FAST, MAIN, "MicroHAR"
    on_main = with_options(MAIN_SPEC, option)
    if tag == "r8":
        if dataset not in WIDE:
            return None
        if MAIN == MAIN_SPEC and all(f1(on_main, d) is not None for d in WIDE):
            return on_main, MAIN, "MicroHAR"
        return spec(option), STAND_IN[FAST_SPEC], "the separable variant"
    if MAIN == MAIN_SPEC and complete_runs(on_main):
        return on_main, MAIN, "MicroHAR"
    return spec(option), STAND_IN[FAST_SPEC], "the separable variant"


def f1(model: str, dataset: str) -> float | None:
    scores = []
    for seed in SEEDS:
        path = ROOT / "runs" / run_name(model, dataset, seed, 3.0) / "result.json"
        if not path.exists():
            return None
        try:
            run = load_run(path)
        except SystemExit:  # unfinished folds
            return None
        scores.append(macro_f1(sum(run.cms.values())))
    return 100 * float(np.mean(scores))


def board(model: str, dataset: str) -> tuple[float, float, float] | None:
    """Mean latency (ms), used tensor arena (peak RAM of the tensors), and firmware flash of the full deployment."""
    path = TFLM / model / f"{dataset}.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    if r.get("status") != "runs_within_window":
        return None
    return r["mean_ms"], r["memory"]["tensor_arena_used_bytes"], r["flash_bytes"]


def names_of(dataset: str, k: int, datasets_dir: Path, activity_csv: Path) -> list[str] | None:
    """Class names in id order: from the whar-datasets cache, else from figures/activity.csv when it lists every
    class of the dataset (no class left out, so its rows are in id order)."""
    names = class_names(dataset, datasets_dir)
    if names is not None:
        return names
    with activity_csv.open() as f:
        rows = [r["class"] for r in csv.DictReader(f) if r["dataset"] == dataset]
    return rows if len(rows) == k else None


def gm(x: list[float]) -> float:
    return float(np.exp(np.mean(np.log(x))))


def signed(x: float) -> str:
    """Signed, one decimal; values that round to zero get no sign."""
    if round(x, 1) == 0:
        return "$0.0$"
    return f"${'+' if x > 0 else '-'}{abs(x):.1f}$"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=ROOT.parent / "NanoHAR")
    ap.add_argument("--datasets-dir", type=Path, default=Path("/Volumes/Samsung SSD/nano-har/datasets"))
    a = ap.parse_args()
    v: dict[str, str] = {}
    table_rows: dict[str, list[str]] = {"architecture": [], "deployment": []}
    per_dataset: dict[str, dict[str, float]] = {}  # tag -> dataset -> delta F1, for tables/ablation-datasets.tex
    per_ms: dict[str, dict[str, float]] = {}  # tag -> dataset -> latency ratio, for tables/ablation-latency.tex
    for tag, label, option, section, in_table in VARIANTS:
        deltas, params, macs, groups, missing_ms = {}, [], [], {g: [] for g in GROUPS}, []
        ms, ram, flash = [], [], []
        split = {"transition": [], "fall": []}
        applicable = [ds for ds in DATASETS if pair(tag, option, ds.id)]
        complete = True
        for ds in applicable:
            variant, reference, base = pair(tag, option, ds.id)
            fv, fr = f1(variant, ds.id), f1(reference, ds.id)
            if fv is None or fr is None:
                complete = False
                break
            deltas[ds.id] = fv - fr
            mv, mr = build_model(variant, ds.T, ds.C, ds.K), build_model(reference, ds.T, ds.C, ds.K)
            params.append(count_parameters(mv) / count_parameters(mr))
            macs.append(count_macs(mv, ds.T, ds.C) / count_macs(mr, ds.T, ds.C))
            bv, br = board(variant, ds.id), board(reference, ds.id)
            if bv is None or br is None:
                missing_ms.append(ds.id)
            else:
                ms.append(bv[0] / br[0])
                per_ms.setdefault(tag, {})[ds.id] = tuple(x / y for x, y in zip(bv, br))  # latency, RAM, flash
                ram.append(bv[1] / br[1])
                flash.append(bv[2] / br[2])
            names = names_of(ds.id, ds.K, a.datasets_dir, a.paper_dir / "figures" / "activity.csv")
            cv, cr = (class_f1(ROOT / "runs", m, ds.id, list(SEEDS)) for m in (variant, reference))
            if names is not None and len(names) == len(cv):
                for name, x, y in zip(names, cv, cr):
                    if (g := group_of(ds.id, name)) is not None:
                        groups[g].append(x - y)
                        if g == GROUPS[2]:  # brief events split as in the activity figure
                            split["fall" if norm(name) in FALLS else "transition"].append(x - y)
        if not complete:
            print(f"{tag}: runs not finished on every dataset, left out")
            continue
        per_dataset[tag] = dict(deltas)
        d = np.array(list(deltas.values()))
        quiet = [x for k, x in deltas.items() if k != NOISY]
        key = f"abl/{tag}"
        v[f"{key}/base"] = base
        v[f"{key}/n"] = str(len(d))
        v[f"{key}/delta"] = signed(d.mean())
        v[f"{key}/median"] = signed(float(np.median(d)))
        v[f"{key}/delta/quiet"] = signed(float(np.mean(quiet)))
        v[f"{key}/wins"] = str(int((np.round(d, 1) > 0).sum()))
        v[f"{key}/losses"] = str(int((np.round(d, 1) < 0).sum()))
        v[f"{key}/params"] = f"{gm(params):.2f}"
        v[f"{key}/macs"] = f"{gm(macs):.2f}"
        if ms:
            v[f"{key}/ms"] = f"{gm(ms):.2f}"
            v[f"{key}/ms/min"], v[f"{key}/ms/max"] = f"{min(ms):.2f}", f"{max(ms):.2f}"
            v[f"{key}/ram"], v[f"{key}/flash"] = f"{gm(ram):.2f}", f"{gm(flash):.2f}"
            v[f"{key}/ram/min"], v[f"{key}/ram/max"] = f"{min(ram):.2f}", f"{max(ram):.2f}"
        for g, x in groups.items():
            if x:
                v[f"{key}/{GROUP_TAG[g]}"] = signed(float(np.mean(x)))
                v[f"{key}/{GROUP_TAG[g]}/n"] = str(len(x))
        for sub, x in split.items():
            if x:
                v[f"{key}/{sub}"] = signed(float(np.mean(x)))
                v[f"{key}/{sub}/n"] = str(len(x))
        worst = min(deltas, key=deltas.get)
        best = max(deltas, key=deltas.get)
        by_id = {ds.id: ds.name for ds in DATASETS}
        v[f"{key}/worst/dataset"], v[f"{key}/worst/delta"] = by_id[worst], signed(deltas[worst])
        v[f"{key}/best/dataset"], v[f"{key}/best/delta"] = by_id[best], signed(deltas[best])
        print(f"{tag:10s} n={len(d):2d} delta {d.mean():+.2f} median {np.median(d):+.2f} w/o {NOISY} "
              f"{np.mean(quiet):+.2f}  {int((np.round(d, 1) > 0).sum())}/{int((np.round(d, 1) < 0).sum())}  params x{gm(params):.2f}  MACs x{gm(macs):.2f}  "
              f"board x{gm(ms):.2f} ({len(ms)} datasets{', missing ' + ' '.join(missing_ms) if missing_ms else ''})  "
              + "  ".join(f"{GROUP_TAG[g]} {np.mean(x):+.2f} ({len(x)})" for g, x in groups.items() if x))
        if in_table:
            board_cols = " & ".join(v.get(f"{key}/{c}", "--") for c in ("ms", "ram", "flash"))
            delta_cell = v[f"{key}/delta"]  # mean over all datasets; without w-HAR only as a key for the text
            table_rows["architecture"].append(
                f"    {label} & {v[f'{key}/macs']} & {board_cols} & {delta_cell} & "
                f"{v[f'{key}/wins']}/{v[f'{key}/losses']} \\\\")
    # Memory layout: the same trained MicroHAR exported directly (no folding), deployed on the datasets where it ran.
    # Same weights, so macro-F1 is unchanged by construction; costs relative to the deployed layout.
    direct = "micro-har-direct+" + MAIN_SPEC.split("+", 1)[1]
    pairs = {ds.id: (board(direct, ds.id), board(MAIN, ds.id)) for ds in DATASETS}
    pairs = {d: p for d, p in pairs.items() if p[0] and p[1]}
    if pairs and MAIN == MAIN_SPEC:
        r = [[x / y for x, y in zip(*p)] for p in pairs.values()]
        key = "abl/direct"
        v[f"{key}/n"] = str(len(pairs))
        v[f"{key}/datasets"] = ", ".join(next(d.name for d in DATASETS if d.id == i) for i in pairs)
        for j, c in enumerate(("ms", "ram", "flash")):
            v[f"{key}/{c}"] = f"{gm([x[j] for x in r]):.2f}"
            v[f"{key}/{c}/min"], v[f"{key}/{c}/max"] = f"{min(x[j] for x in r):.2f}", f"{max(x[j] for x in r):.2f}"
        table_rows["deployment"].append(
            f"    Direct export & 1.00 & {v[f'{key}/ms']} & {v[f'{key}/ram']} & {v[f'{key}/flash']} & -- & -- \\\\")
        print(f"direct     n={len(pairs)} ms x{v[f'{key}/ms']} ({v[f'{key}/ms/min']}-{v[f'{key}/ms/max']}) "
              f"ram x{v[f'{key}/ram']} flash x{v[f'{key}/flash']}")
    lines = [r"% generated by micro-har/scripts/paper_ablation.py, do not edit",
             r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"  \toprule",
             r"  Variant & MACs & Lat. & RAM & Flash & $\Delta$F1 & W/L \\", r"  \midrule"]
    lines += table_rows["architecture"] + table_rows["deployment"]  # one list, no groups
    lines += [r"  \bottomrule", r"\end{tabular*}", ""]
    (a.paper_dir / "tables" / "ablation.tex").write_text("\n".join(lines))
    # Appendix (table*): per dataset, MicroHAR's macro-F1 and, for every variant of tables/ablation.tex, the change in
    # macro-F1 and the latency, peak RAM, and flash relative to its reference. The direct export has no F1 change.
    tags = [t for t, *_ in VARIANTS if t in per_dataset]
    labels = {"short": "Short view only", "long": "Long view only", "mixing": "Separable mixing",
              "attention": "Attention pooling", "r8": "$r = 8$", "direct": "Direct export"}
    per_ms["direct"] = {d: tuple(x / y for x, y in zip(*p)) for d, p in pairs.items()}
    groups = [(t, True) for t in tags] + [("direct", False)]
    width = [4 if f1col else 3 for _, f1col in groups]
    head, rules, sub, col = [], [], [], 3
    for (t, f1col), w in zip(groups, width):
        head.append(f"\\multicolumn{{{w}}}{{c}}{{{labels[t]}}}")
        rules.append(f"\\cmidrule(lr){{{col}-{col + w - 1}}}")
        sub.append(("$\\Delta$F1 & " if f1col else "") + "Lat. & RAM & Flash")
        col += w
    lines = [r"% generated by micro-har/scripts/paper_ablation.py, do not edit",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr" + "r" * sum(width) + r"@{}}", r"  \toprule",
             "  & & " + " & ".join(head) + r" \\", "  " + "".join(rules),
             "  Dataset & F1 & " + " & ".join(sub) + r" \\", r"  \midrule"]
    for ds in DATASETS:
        cells = [f"{f1(MAIN, ds.id):.1f}"]
        for t, f1col in groups:
            if f1col:
                cells.append(signed(per_dataset[t][ds.id]) if ds.id in per_dataset[t] else "--")
            c = per_ms.get(t, {}).get(ds.id)
            cells += [f"{x:.2f}" for x in c] if c else ["--"] * 3
        lines.append(f"  {ds.name} & " + " & ".join(cells) + r" \\")
    lines += [r"  \bottomrule", r"\end{tabular*}", ""]
    (a.paper_dir / "tables" / "ablation-datasets.tex").write_text("\n".join(lines))
    (a.paper_dir / "variables-ablation.tex").write_text(
        "% generated by micro-har/scripts/paper_ablation.py, do not edit\n"
        + "".join(f"\\nvdef{{{k}}}{{{x}}}\n" for k, x in sorted(v.items())))
    print(f"wrote {len(v)} numbers to {a.paper_dir / 'variables-ablation.tex'} and tables/ablation.tex")


if __name__ == "__main__":
    main()
