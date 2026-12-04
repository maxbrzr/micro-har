"""Results figure and table for the MicroHAR paper.

Collects, for each benchmark dataset and model, pooled macro-F1 over the finished seeds, parameters and MACs
(micro_har.cost, BatchNorm excluded), MCU latency estimated with the per-kernel latency model
(micro_har.latency, kernels only), and the measured latency of the complete int8 TFLM deployment on the nRF5340
(mcu/tflm_results, shown in the figure). Writes

    <paper>/figures/results.pdf     2 rows x 8 datasets; per dataset: macro-F1, measured latency, peak RAM
    <paper>/tables/results.tex      macro-F1 per dataset with the paired subject bootstrap against the baseline
    <paper>/tables/summary.tex      one row per model: mean macro-F1, cost as geometric mean relative to the baseline,
                                    datasets that fit and meet the budget
    <paper>/figures/pareto.pdf      macro-F1 difference against relative latency, peak RAM and flash, Pareto fronts
    <paper>/tables/ptq.tex          macro-F1 before and after int8 post-training quantization, per dataset and model
                                    (mcu/results/ptq.csv from mcu/ptq/score.py)
    <paper>/figures/results.csv     every number in the figure
    <paper>/variables.tex           every number the text uses, as \\nv{key}

A dataset counts as finished for a model only when all requested seeds are complete; anything else is shown as
pending. Run from the repo root:

    uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from micro_har import cost  # noqa: E402
from micro_har import latency as latency_model  # noqa: E402
from micro_har.benchmark import DATASETS  # noqa: E402
from micro_har.evaluate import Run, check_comparable, holm, load_run, paired_bootstrap, two_sided_p  # noqa: E402
from micro_har.metrics import macro_f1  # noqa: E402
from micro_har.train import run_name  # noqa: E402


# The paper's two variants (scripts/paper_models.py): MicroHAR (FULL, full mixing convolutions) and MicroHAR-Fast
# (FAST, depthwise-separable mixing blocks). Keys keep their tags: mh = MicroHAR-Fast, full = MicroHAR.
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_models import FAST, MAIN  # noqa: E402

MODELS = {"liteway-light": "LITEWAY-Light", FAST: "MicroHAR-Fast"}
COST = {"liteway-light": cost.liteway_light, FAST: cost.micro_har}
LATENCY = {"liteway-light": latency_model.liteway_ms, FAST: latency_model.micro_har_ms}
# Every model of the results figure (Sec. 5.2 baselines), in plotting order. Models without finished runs are shown as
# pending, a missing cost model, latency estimate or deployment as n/a. CNN-HAR's
# estimate leaves out LocalResponseNorm (no int8 kernel), a lower bound. The table and the text compare MODELS only.
FULL = MAIN
FIGURE_MODELS = {"random-forest": "Random forest", "cnn-har": "CNN-HAR", "tinyhar": "TinyHAR", "mlp-har": "MLP-HAR",
                 "tinierhar": "TinierHAR", "liteway": "LITEWAY", "liteway-light": "LITEWAY-Light", FAST: "MicroHAR-Fast",
                 FULL: "MicroHAR"}
# Models shown in the figures and tables, in this order: MicroHAR first, the baselines from the fastest neural one to
# the slowest, and the random forest last. MicroHAR-Fast (separable mixing) appears only in the ablations (Sec. 7)
# and stays in FIGURE_MODELS for the variables that the ablation text uses.
SHOWN = [FULL, "liteway-light", "liteway", "tinierhar", "mlp-har", "tinyhar", "cnn-har", "random-forest"]
# Our variants are compared with the baselines, not with each other, wherever the text speaks of "other models".
OURS = (FAST, FULL)
# One distinct hue per baseline, two blues for the LITEWAY family, light and dark orange for MicroHAR-Fast and
# MicroHAR (same order as above).
PALETTE = ["#e6d9a8", "#c4b3e0", "#8fcfc6", "#f2a7b8", "#a9d39e", "#c7d6ea", "#6f93c7", "#a3501b", "#e08a3c"]
COST[FULL] = lambda T, D, C: cost.micro_har(T, D, C, full_mix=True)  # noqa: E731
LATENCY[FULL] = lambda T, D, C: latency_model.micro_har_ms(T, D, C, full_mix=True)  # noqa: E731
COST["cnn-har"] = cost.cnn_har
COST["tinyhar"] = cost.tiny_har
COST["mlp-har"] = cost.mlp_har
COST["tinierhar"] = cost.tinierhar
COST["liteway"] = cost.liteway
LATENCY["cnn-har"] = latency_model.cnn_har_ms
# Arrows: higher is better (F1), lower is better (costs). The row labels are rotated by 90 degrees, so a right
# arrow points up and a left arrow points down.
METRICS = [("f1", r"Macro-F1 (%) $\rightarrow$"), ("latency_tflm", r"Latency (ms) $\leftarrow$"),
           ("ram_tflm", r"Peak RAM (KB) $\leftarrow$")]  # flash: Table 4 and Figure 7
# Board limits drawn into the cost panels: the real-time budget (half of the 3 s window, Sec. 5.4) and the tensor
# arena of HARena's firmware (what a model can use of the 512 KB of RAM).
BUDGET_MS = 1500.0
# Lower limit of the macro-F1 panels (%).
F1_LOW = 30.0
# Flash of the nRF5340 application core, the limit of the flash panels (the firmware image must fit).
FLASH_KB = 1024.0
# Measured latency of the complete int8 TFLM deployment on the nRF5340 (mcu/tflm/run.py, findings 8.6). The latency
# model estimate ("latency") stays in the CSV and the text's kernel-level ratios.
TFLM_RESULTS = Path(__file__).resolve().parents[1] / "mcu" / "tflm_results" / "main" / "experiments"


# The random forest is not a TFLM model: plain C firmware on the same board (mcu/forest, int8 since findings 11.13). RAM is
# its working buffers (float32 window, int16 channel copy, int8 features, votes), the counterpart of the arena; flash the whole
# firmware. A dataset missing from the CSV did not fit the flash (WEAR).
FOREST_RESULTS = Path(__file__).resolve().parents[1] / "mcu" / "results" / "nrf5340_forest.csv"


def forest_result(dataset: str) -> dict:
    rows = {r["dataset"]: r for r in csv.DictReader(FOREST_RESULTS.open())} if FOREST_RESULTS.exists() else {}
    if dataset not in rows:
        return dict(latency_tflm=np.nan, ram_tflm=np.nan, flash_tflm=np.nan,
                    tflm_status="does not fit" if rows else "n/a")
    r = rows[dataset]
    if r["predicted"] != r["expected"] or r.get("feature_mismatches", "0") != "0":
        raise SystemExit(f"forest on the board disagrees with Python on {dataset}")
    return dict(latency_tflm=int(r["median_cycles"]) / 128e3, ram_tflm=int(r["ram_bytes"]) / 1024,
                flash_tflm=int(r["firmware_flash_bytes"]) / 1024, tflm_status="ok")


def forest_params(dataset: str, n_classes: int) -> float:
    """Learned values of the forest: one split threshold per internal node and one class probability per class and
    leaf (the feature index of each split and the tree layout are structure, not counted). No MACs: the forest
    computes features and compares, it does not multiply-accumulate."""
    rows = {r["dataset"]: r for r in csv.DictReader(FOREST_RESULTS.open())} if FOREST_RESULTS.exists() else {}
    if dataset not in rows:
        return np.nan
    nodes, leaves = int(rows[dataset]["nodes"]), int(rows[dataset]["leaves"])
    return float(nodes - leaves + leaves * n_classes)


# Int8 post-training quantization of every trained fold model (mcu/ptq, findings 11.11 to 11.15). A model and dataset
# missing from the CSV has at least one fold whose int8 model fails to run (TFLite's int8 DIV with a divisor that
# quantizes to zero: TinyHAR on 10 datasets, TinierHAR on UTD-MHAD). The float macro-F1 shown next to it is the run's
# (Figure 5); the int8 evaluation reproduces it to within 0.1 points (MHEALTH, findings 11.15).
PTQ_RESULTS = Path(__file__).resolve().parents[1] / "mcu" / "results" / "ptq.csv"


def ptq_results() -> dict[tuple[str, str], float]:
    """(model, dataset) -> int8 macro-F1 in %, pooled over folds, mean over seeds (all 3 seeds required)."""
    rows = list(csv.DictReader(PTQ_RESULTS.open()))
    return {(r["model"], r["dataset"]): float(r["f1_int8"]) for r in rows if int(r["seeds"]) == 3}


def ptq_delta(rows: list[dict], int8: dict) -> dict[str, tuple[float, int]]:
    """Per model: mean change of macro-F1 after int8 quantization over the datasets where it runs, and their number."""
    by = {(r["dataset"], r["model"]): r for r in rows}
    out = {}
    for m in FIGURE_MODELS:
        d = [int8[(m, ds.id)] - by[(ds.id, m)]["f1"] for ds in DATASETS if (m, ds.id) in int8]
        out[m] = (float(np.mean(d)) if d else np.nan, len(d))
    return out


# Baselines deployed in the folded layout of MicroHAR (mcu/tflm/fold.py, findings 18): every baseline whose layers
# can be folded was measured folded, and the folded export is used where it lowers the latency on the board
# (geometric mean over the datasets that fit: LITEWAY-Light 0.84, TinierHAR 0.87, LITEWAY 0.93, TinyHAR 0.998).
# CNN-HAR folded is slower (1.03), so it runs as released, and MLP-HAR has no foldable layer.
FOLDED = {"liteway-light", "liteway", "tinierhar", "tinyhar"}


def tflm_result(model: str, dataset: str, as_released: bool = False) -> dict:
    """Mean ms, used arena (KB), flash (KB) and status; status "does not fit" when the deployment exceeds the board's RAM or
    flash, "n/a" without a deployment. Baselines in FOLDED use their folded export unless as_released."""
    if model == "random-forest":
        return forest_result(dataset)
    path = TFLM_RESULTS / (f"{model}-fold" if model in FOLDED and not as_released else model) / f"{dataset}.json"
    out = dict(latency_tflm=np.nan, ram_tflm=np.nan, flash_tflm=np.nan, tflm_status="n/a")
    if not path.exists():
        return out
    r = json.loads(path.read_text())
    if r.get("status") in ("runs_within_window", "runs_slower_than_window"):
        return dict(latency_tflm=r["mean_ms"], ram_tflm=r["memory"]["tensor_arena_used_bytes"] / 1024,
                    flash_tflm=r["flash_bytes"] / 1024, tflm_status="ok")
    return {**out, "tflm_status": "does not fit" if r.get("status") == "memory_does_not_fit" else "n/a"}


def arena_capacity_kb() -> float:
    """Tensor arena of HARena's firmware, the RAM limit of the figure (the builds differ by a few bytes of alignment,
    the smallest counts)."""
    caps = {json.loads(p.read_text())["memory"]["tensor_arena_capacity_bytes"]
            for p in TFLM_RESULTS.glob("*/*.json") if (json.loads(p.read_text()).get("memory") or {}).get("tensor_arena_capacity_bytes")}
    if max(caps) - min(caps) > 1024:
        raise SystemExit(f"arena capacity differs between builds: {caps}")
    return min(caps) / 1024


def human(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.2f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def tick(y: float) -> str:
    """Axis labels without trailing zeros: 10k, 1M, 2.5k."""
    for scale, unit in ((1e6, "M"), (1e3, "k"), (1, "")):
        if y >= scale or scale == 1:
            return f"{y / scale:.3g}{unit}"


def load_runs(runs_dir: Path, model: str, dataset: str, seeds: list[int]) -> list[Run] | None:
    runs = []
    for seed in seeds:
        path = runs_dir / run_name(model, dataset, seed, 3.0) / "result.json"
        if not path.exists():
            return None
        try:
            runs.append(load_run(path))
        except SystemExit:  # unfinished folds
            return None
    return runs


def align_subjects(reference: list[Run], runs: list[Run], label: str) -> list[Run]:
    """Rename subjects of `runs` to the reference ids when a dataset was re-downloaded with renumbered subjects.

    Subjects are matched by their test windows per class (the row sums of the confusion matrix); the match must be
    one to one. Under leave-one-subject-out the test windows are then identical, only the validation subject of a
    fold may differ (it is chosen by id). Prints a note so the result can be rerun cleanly.
    """
    support = lambda cm: tuple(cm.sum(1).tolist())  # noqa: E731
    ref = {support(cm): s for s, cm in reference[0].cms.items()}
    if set(reference[0].cms) == set(runs[0].cms) and all(
            support(cm) == support(reference[0].cms[s]) for s, cm in runs[0].cms.items()):
        return runs
    if len(ref) != len(reference[0].cms):
        return runs  # supports not unique, leave it to check_comparable
    out = []
    for run in runs:
        own = {support(cm): s for s, cm in run.cms.items()}
        if set(own) != set(ref) or len(own) != len(run.cms):
            return runs
        out.append(replace(run, cms={ref[k]: run.cms[s] for k, s in own.items()}))
    print(f"note: {label} subjects renumbered since the baseline runs, aligned by their test windows "
          f"(validation subjects per fold may differ; rerun the baseline for an exact pairing)")
    return out


def collect(runs_dir: Path, seeds: list[int], baseline: str, n_boot: int):
    rows, comparisons = [], {}
    for ds in DATASETS:
        runs = {m: load_runs(runs_dir, m, ds.id, seeds) for m in FIGURE_MODELS}
        for m in FIGURE_MODELS:
            c = COST[m](ds.T, ds.C, ds.K) if m in COST else None
            scores = [macro_f1(sum(r.cms.values())) for r in runs[m]] if runs[m] else []
            rows.append({
                "dataset": ds.id, "name": ds.name, "model": m,
                "f1": 100 * np.mean(scores) if scores else np.nan,
                "f1_sd": 100 * np.std(scores, ddof=1) if len(scores) > 1 else np.nan,
                "macs": c.macs if c else np.nan,
                "params": c.params if c else forest_params(ds.id, ds.K) if m == "random-forest" else np.nan,
                "latency": LATENCY[m](ds.T, ds.C, ds.K) if m in LATENCY else np.nan,
                **tflm_result(m, ds.id),
            })
        if all(runs[m] for m in MODELS):
            for m in MODELS:
                if m != baseline:
                    runs[m] = align_subjects(runs[baseline], runs[m], f"{ds.id} {m}")
            check_comparable([r for m in MODELS for r in runs[m]])
            comparisons[ds.id] = {
                m: paired_bootstrap([r.cms for r in runs[baseline]], [r.cms for r in runs[m]], n_boot)
                for m in MODELS if m != baseline
            }
    return rows, comparisons


def plot(rows: list[dict], out: Path) -> None:
    sns.set_theme(style="ticks", context="paper", font_scale=0.62)
    palette = dict(zip(FIGURE_MODELS, sns.color_palette(PALETTE)))
    n_cols, n_rows = 8, len(DATASETS) // 8
    fig = plt.figure(figsize=(7.0, 4.5))
    outer = fig.add_gridspec(n_rows, n_cols, hspace=0.08, wspace=0.22)
    by = {(r["dataset"], r["model"]): r for r in rows}
    models = SHOWN
    limits = {"latency_tflm": BUDGET_MS, "ram_tflm": arena_capacity_kb(), "flash_tflm": FLASH_KB}
    for i, ds in enumerate(DATASETS):
        inner = outer[i // n_cols, i % n_cols].subgridspec(len(METRICS), 1, hspace=0.08)
        for j, (key, label) in enumerate(METRICS):
            ax = fig.add_subplot(inner[j])
            values = [by[(ds.id, m)][key] for m in models]
            errors = [by[(ds.id, m)]["f1_sd"] if key == "f1" else np.nan for m in models]
            finite = [v for v in values if np.isfinite(v)]
            top = max(finite + [limits.get(key, 0)]) if finite else 1.0
            # Cost panels span CNN-HAR (tens of thousands of parameters) and MicroHAR (about one thousand): log axis, always.
            log = key != "f1" and len(finite) > 1
            # Macro-F1 from 40 % (all but two values are above it, so the differences stay visible).
            low = min(finite) / 4 if log else (F1_LOW if key == "f1" else 0)
            if log:
                ax.set_yscale("log")

            def value_text(v: float) -> str:
                return f"{v:.1f}" if key == "f1" or v < 100 else human(v)  # at most one decimal

            # Every value is written above its bar (and error bar), a fixed 1.2 pt higher. The upper limit leaves room
            # for the longest rotated label above its starting point.
            panel_pt = ax.get_position().height * fig.get_figheight() * 72
            labels = []
            for x, (m, v, e) in enumerate(zip(models, values, errors)):
                if np.isfinite(v):
                    ax.bar(x, v, width=0.75, color=palette[m], edgecolor="black", linewidth=0.3,
                           yerr=e if np.isfinite(e) else None, error_kw={"elinewidth": 0.4, "capsize": 0})
                    tip = max(v + (e if np.isfinite(e) else 0), low)
                    labels.append((x, tip, value_text(v), "black"))
                else:
                    note = "pending" if key == "f1" else by[(ds.id, m)]["tflm_status"]
                    labels.append((x, low, note, "0.45"))
            needed = [limits[key] * 1.5] if key in limits else []
            for _, y, text, _ in labels:
                rest = 1 - (1.2 + 0.6 * 3.6 * len(text) + 1) / panel_pt  # share of the panel below the label
                needed.append(low * (y / low) ** (1 / rest) if log else low + (y - low) / rest)
            high = max(needed + [100 if key == "f1" else top])
            for x, y, text, color in labels:
                ax.annotate(text, (x, y), xytext=(0, 1.2), textcoords="offset points", rotation=90, ha="center",
                            va="bottom", fontsize=3.6, color=color)
            if key in limits:
                ax.axhline(limits[key], color="#b2182b", linewidth=0.5, linestyle=(0, (3, 2)), zorder=0)
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.set_ylim(low, high)
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=4.2, length=1.5, pad=1)
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=3) if log
                                       else matplotlib.ticker.FixedLocator([30, 65, 100]) if key == "f1"
                                       else matplotlib.ticker.MaxNLocator(2))
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda y, _: tick(y)))
            sns.despine(ax=ax)
            if i % n_cols == 0:
                ax.set_ylabel(label, fontsize=4.8, labelpad=1.5)
            if j == 0:
                ax.set_title(ds.name, fontsize=5.6, pad=2)
    handles = [matplotlib.patches.Patch(facecolor=palette[m], edgecolor="black", linewidth=0.3, label=FIGURE_MODELS[m])
               for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=0.9, handlelength=1.4)
    fig.subplots_adjust(left=0.045, right=0.997, top=0.974, bottom=0.07)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


COST_KEYS = ("params", "macs", "latency_tflm", "ram_tflm", "flash_tflm")
# REFERENCE: MicroHAR-Fast, the reference of the gm/, vsmh/ and ptq/mh/ keys (the text's "MicroHAR-Fast" numbers).
# TABLE_REFERENCE: MicroHAR, the reference of the summary table, the Pareto figure and the int8 table, whose costs
# are multiples of MicroHAR's on the same datasets (it fits on all of them).
REFERENCE = FAST
TABLE_REFERENCE = FULL


def latency_order(rows: list[dict]) -> list[str]:
    """Models from the slowest to the fastest (geometric mean of the measured latency relative to the reference on the
    datasets where both fit), so the fastest bar is the rightmost."""
    stats = relative(rows, REFERENCE)
    return sorted(FIGURE_MODELS, key=lambda m: -(1.0 if m == REFERENCE else stats[m]["latency_tflm"]))


def geomean(xs) -> float:
    xs = list(xs)
    return float(np.exp(np.mean(np.log(xs)))) if xs else np.nan


def relative(rows: list[dict], reference: str) -> dict:
    """Per model and cost: geometric mean over datasets of cost / reference cost on the same dataset, over the datasets
    on which both have the value (deployment costs: where the model fits). The reference itself gets its absolute
    geometric mean. Also the mean macro-F1 difference to the reference and the per-dataset points of the figure."""
    by = {(r["dataset"], r["model"]): r for r in rows}
    out = {}
    for m in FIGURE_MODELS:
        stats = {}
        for key in COST_KEYS:
            pairs = [(by[(d.id, m)][key], by[(d.id, reference)][key]) for d in DATASETS
                     if np.isfinite(by[(d.id, m)][key]) and np.isfinite(by[(d.id, reference)][key])]
            stats[key] = geomean(a for a, _ in pairs) if m == reference else geomean(a / b for a, b in pairs)
            stats[f"{key}/n"] = len(pairs)
            stats[f"{key}/points"] = [(d.id, by[(d.id, m)][key] / by[(d.id, reference)][key],
                                       by[(d.id, m)]["f1"] - by[(d.id, reference)]["f1"]) for d in DATASETS
                                      if np.isfinite(by[(d.id, m)][key]) and np.isfinite(by[(d.id, reference)][key])
                                      and np.isfinite(by[(d.id, m)]["f1"]) and np.isfinite(by[(d.id, reference)]["f1"])]
        f1 = [by[(d.id, m)]["f1"] for d in DATASETS]
        stats["f1"] = float(np.mean(f1)) if all(np.isfinite(f1)) else np.nan
        stats["delta"] = stats["f1"] - float(np.mean([by[(d.id, reference)]["f1"] for d in DATASETS]))
        fit = [by[(d.id, m)] for d in DATASETS if by[(d.id, m)]["tflm_status"] == "ok"]
        # Macro-F1 difference to the reference on the datasets where the model fits, the y value of its Pareto point.
        stats["fit_delta"] = (float(np.mean([r["f1"] - by[(r["dataset"], reference)]["f1"] for r in fit]))
                              if fit and m != reference else np.nan)
        deployed = any(by[(d.id, m)]["tflm_status"] != "n/a" for d in DATASETS)
        stats["fit"] = len(fit) if deployed else np.nan
        stats["budget"] = sum(r["latency_tflm"] <= BUDGET_MS for r in fit) if deployed else np.nan
        out[m] = stats
    return out


def front(points: dict[str, tuple[float, float]]) -> list[str]:
    """Models on the Pareto front of (cost, macro-F1): no other model is at most as costly and at least as accurate,
    and strictly better in one of the two."""
    return [m for m, (c, f) in points.items()
            if not any((c2 <= c and f2 >= f) and (c2 < c or f2 > f) for m2, (c2, f2) in points.items() if m2 != m)]


def summary(rows: list[dict], reference: str, out: Path) -> None:
    """tables/summary.tex: one row per model. Mean macro-F1 over the 16 datasets (once all are finished). Costs as the
    geometric mean over datasets, absolute for the reference (MicroHAR, deployed on every dataset) and relative to
    it for every other model, on the datasets where that model fits. Int8 the same for the int8 macro-F1. Fits and Timely: datasets on which the
    deployment fits the board and also meets the real-time budget. Bold: best per column."""
    n = len(DATASETS)
    stats = relative(rows, reference)
    absolute = {"params": human, "macs": human, "latency_tflm": lambda x: f"{x:.1f}" if x < 100 else f"{x:,.0f}",
                "ram_tflm": lambda x: f"{x:.1f}" if x < 100 else f"{x:.0f}", "flash_tflm": lambda x: f"{x:.0f}"}

    def ratio(x: float) -> str:
        return f"{x:.2f}$\\times$" if x < 10 else f"{x:.0f}$\\times$"

    # Int8: absolute macro-F1 after int8 quantization, like F1 over every dataset where the int8 model runs
    # (host evaluation, independent of whether the deployment fits the board).
    q = ptq_results()
    int8 = {}
    for m in FIGURE_MODELS:
        ds = [d.id for d in DATASETS if (m, d.id) in q]
        int8[m] = (float(np.mean([q[(m, d)] for d in ds])) if ds else np.nan, len(ds))
        stats[m]["int8"] = int8[m][0]
    cols = [("F1", "f1", max), ("Int8", "int8", max), ("Params", "params", min), ("MACs", "macs", min), ("Lat.", "latency_tflm", min),
            ("RAM", "ram_tflm", min), ("Flash", "flash_tflm", min), ("Fits", "fit", max), ("RT", "budget", max)]
    # Compare in units of the reference: 1 for the reference itself.
    unit = lambda m, key: 1.0 if (m == reference and key in COST_KEYS) else stats[m][key]  # noqa: E731
    # Baselines in the order of the results figure (slowest first), then our two variants in their own block, with
    # the reference (MicroHAR, absolute values) last.
    order = SHOWN
    lines = []
    for m in order:
        name = FIGURE_MODELS[m]
        cells = []
        for _, key, better in cols:
            x = stats[m][key]
            if not np.isfinite(x):
                cells.append("pending" if key == "f1" else "--")
                continue
            if key in COST_KEYS:
                text = (absolute[key](x) if m == reference else ratio(x)).replace(",", "{,}")
            elif key == "int8":  # superscript: datasets where the int8 model runs, if not all
                text = f"{x:.1f}" + ("" if int8[m][1] == n else f"$^{{{int8[m][1]}}}$")
            else:
                text = f"{x:.1f}" if key == "f1" else f"{x:.0f}"
            # Bold: the best neural model; the random forest, in its own row, only where it beats all of them.
            values = [unit(o, key) for o in SHOWN if o != "random-forest" and np.isfinite(stats[o][key])]
            best = better(values)
            if m == "random-forest":
                wins = better(best, unit(m, key)) == unit(m, key) and not np.isclose(unit(m, key), best, rtol=1e-9)
                head = text.split("$")[0]
                cells.append(f"\\textbf{{{head}}}" + text[len(head):] if wins else text)
                continue
            bold = f"$\\mathbf{{{text[1:-1]}}}$" if text.startswith("$") and text.endswith("$") else f"\\textbf{{{text.split('$')[0]}}}" + text[len(text.split('$')[0]):]
            cells.append(bold if np.isclose(unit(m, key), best, rtol=1e-9) else text)
        lines.append(f"    {name} & " + " & ".join(cells) + " \\\\")
        if m == reference or SHOWN[SHOWN.index(m) + 1:] == ["random-forest"]:  # MicroHAR, neural baselines, forest
            lines.append("  \\midrule")
    out.write_text("\n".join([
        "% Generated by micro-har/scripts/paper_results.py. Do not edit by hand.",
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr@{}}",
        "  \\toprule",
        f"  & & & & & \\multicolumn{{3}}{{c}}{{nRF5340}} & \\multicolumn{{2}}{{c}}{{of {n}}} \\\\",
        "  \\cmidrule(lr){6-8}\\cmidrule(l){9-10}",
        "  Model & " + " & ".join(h for h, *_ in cols) + " \\\\",
        "  \\midrule",
        *lines,
        "  \\bottomrule",
        "\\end{tabular*}",
        "",
    ]))


def pareto(rows: list[dict], reference: str, out: Path) -> dict[str, list[str]]:
    """figures/pareto.pdf: macro-F1 difference against latency, peak RAM and flash, each relative to the reference
    on the same dataset. Small points: one per model and dataset where the model fits and its runs are finished.
    Large markers: geometric mean of the cost ratio and mean F1 difference over those datasets. Dotted: Pareto front of
    the large markers. Returns the front members per cost."""
    stats = relative(rows, reference)
    palette = dict(zip(FIGURE_MODELS, sns.color_palette(PALETTE)))
    sns.set_theme(style="ticks", context="paper", font_scale=0.62)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    fronts = {}
    for ax, (key, label) in zip(axes, (("latency_tflm", "Latency"), ("ram_tflm", "Peak RAM"), ("flash_tflm", "Flash"))):
        agg = {}
        for m in SHOWN:
            pts = stats[m][f"{key}/points"]
            if not pts:
                continue
            xs, ys = [p[1] for p in pts], [p[2] for p in pts]
            ax.scatter(xs, ys, s=4, color=palette[m], edgecolor="black", linewidth=0.15, alpha=0.75, zorder=2)
            agg[m] = (geomean(xs), float(np.mean(ys)))
        members = front(agg)
        fronts[key] = members
        line = sorted(agg[m] for m in members)
        if len(line) > 1:
            ax.plot(*zip(*line), color="black", linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=1)
        for m, (x, y) in agg.items():
            ax.scatter([x], [y], s=26, marker="D", color=palette[m], edgecolor="black",
                       linewidth=0.8 if m in members else 0.3, zorder=3)
        ax.axhline(0, color="0.7", linewidth=0.4, zorder=0)
        ax.axvline(1, color="0.7", linewidth=0.4, zorder=0)
        ax.set_xscale("log")
        low, high = ax.get_xlim()
        span = high / low  # decades only on the widest axis (the random forest is ~0.03x MicroHAR's latency)
        ticks = ((0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10) if span < 30 else (0.25, 0.5, 1, 2, 5, 10, 25)
                 if span < 1000 else (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100))
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([t for t in ticks if low <= t <= high]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}$\\times$"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(f"{label} relative to {FIGURE_MODELS[reference]} $\\leftarrow$", fontsize=5.5, labelpad=1.5)
        ax.tick_params(labelsize=5, length=1.5, pad=1)
        sns.despine(ax=ax)
    axes[0].set_ylabel("Macro-F1 difference (points) $\\rightarrow$", fontsize=5.5, labelpad=1.5)
    shown = [m for m in SHOWN if stats[m]["latency_tflm/points"] or stats[m]["ram_tflm/points"]]
    handles = [matplotlib.lines.Line2D([], [], marker="D", linestyle="", markersize=4.5, markerfacecolor=palette[m],
                                       markeredgecolor="black", markeredgewidth=0.3, label=FIGURE_MODELS[m]) for m in shown]
    fig.legend(handles=handles, loc="lower center", ncol=len(shown), frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.97, bottom=0.27, wspace=0.08)
    fig.savefig(out)
    plt.close(fig)
    return fronts


def ptq_table(rows: list[dict], out: Path) -> None:
    """tables/ptq.tex: macro-F1 in float and after int8 post-training quantization, datasets x models, in the order
    of the summary table. fails: the int8 model does not run on at least one fold."""
    by = {(r["dataset"], r["model"]): r for r in rows}
    int8 = ptq_results()
    delta = ptq_delta(rows, int8)
    order = SHOWN
    head = {"random-forest": "Rand.\\ forest", "liteway-light": "LW-Light", FAST: "MicroHAR-Fast", FULL: "MicroHAR"}  # one line each
    k = len(order)
    lines = ["% Generated by micro-har/scripts/paper_results.py. Do not edit by hand.",
             f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}l{'rr' * k}@{{}}}}",
             "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\makebox[0pt]{{{head.get(m, FIGURE_MODELS[m])}}}}}"  # zero width: a wide name must not widen its last column
                                for m in order) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(k)),
             "Dataset & " + " & ".join("FP32 & int8" for _ in order) + " \\\\",
             "\\midrule"]
    for ds in DATASETS:
        cells = []
        best = max(round(by[(ds.id, m)]["f1"], 1) for m in order)  # bold: best float macro-F1 (replaces tables/results)
        best8 = max((round(int8[(m, ds.id)], 1) for m in order if (m, ds.id) in int8), default=None)  # bold: best int8
        for m in order:
            f = by[(ds.id, m)]["f1"]
            q = int8.get((m, ds.id))
            pending = delta[m][1] == 0  # no PTQ results for this model yet
            ft = f"{f:.1f}"
            qt = "--" if pending else "fails" if q is None else f"{q:.1f}"
            cells += [f"\\textbf{{{ft}}}" if round(f, 1) == best else ft,
                      f"\\textbf{{{qt}}}" if q is not None and not pending and round(q, 1) == best8 else qt]
        lines.append(f"{ds.name} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    lines.append("Mean FP32 & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{np.mean([by[(ds.id, m)]['f1'] for ds in DATASETS]):.1f}}}" for m in order) + " \\\\")
    lines.append("SD over seeds & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{np.nanmean([by[(ds.id, m)]['f1_sd'] for ds in DATASETS]):.1f}}}" for m in order) + " \\\\")
    lines.append("$\\Delta$ (datasets) & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{${delta[m][0]:+.1f}$ ({delta[m][1]})}}" if delta[m][1] else "\\multicolumn{2}{c}{--}"
        for m in order) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    out.write_text(no_signed_zero("\n".join(lines)) + "\n")


def fold_table(out: Path) -> None:
    """Appendix table: every baseline exported as released and in the folded layout of MicroHAR (mcu/tflm/fold.py,
    findings 18.1). Ratios are geometric means of folded / released over the datasets where both fit."""
    artifacts = TFLM_RESULTS.parents[0] / "artifacts"
    lines = ["% Generated by micro-har/scripts/paper_results.py. Do not edit by hand.",
             "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrrrrl@{}}", "\\toprule",
             " & & \\multicolumn{3}{c}{Folded / released} & & \\\\", "\\cmidrule(lr){3-5}",
             "Model & Conv. & Lat. & RAM & Flash & Fits & Deployed \\\\", "\\midrule"]
    for m in ("liteway-light", "liteway", "tinierhar", "tinyhar", "cnn-har", "mlp-har"):
        name = FIGURE_MODELS[m]
        meta = artifacts / f"{m}-fold" / "uci_har" / "window_3s" / "export.json"
        if m == "mlp-har" or not meta.exists():
            lines.append(f"{name} & 0 & \\multicolumn{{3}}{{c}}{{no such layer}} & & released \\\\")
            continue
        convs = sum(not f.startswith("block ") for f in json.loads(meta.read_text())["folded_layers"])
        res = {d.id: (tflm_result(m + "-fold", d.id), tflm_result(m, d.id, as_released=True)) for d in DATASETS}
        both = [d for d, (f, r) in res.items() if f["tflm_status"] == "ok" and r["tflm_status"] == "ok"]
        ratio = {k: geomean(res[d][0][k] / res[d][1][k] for d in both) for k in ("latency_tflm", "ram_tflm", "flash_tflm")}
        fits = sum(f["tflm_status"] == "ok" for f, _ in res.values())
        fits_r = sum(r["tflm_status"] == "ok" for _, r in res.values())
        deployed = "folded" if m in FOLDED else "released"
        lines.append(f"{name} & {convs} & {ratio['latency_tflm']:.2f} & {ratio['ram_tflm']:.2f} & {ratio['flash_tflm']:.2f}"
                     f" & {fits if fits == fits_r else f'{fits} ({fits_r})'} & {deployed} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    out.write_text("\n".join(lines) + "\n")


def table(rows: list[dict], comparisons: dict, baseline: str, out: Path) -> None:
    """tables/results.tex: macro-F1 of MicroHAR and the baseline per dataset, and the difference."""
    by = {(r["dataset"], r["model"]): r for r in rows}
    lines = [
        "% Generated by micro-har/scripts/paper_results.py. Do not edit by hand.",
        "\\begin{tabular}{@{}lrrr@{}}",
        "\\toprule",
        f"Dataset & {FIGURE_MODELS[FULL]} & {MODELS[baseline]} & $\\Delta$ \\\\",
        "\\midrule",
    ]
    done = [d.id for d in DATASETS if np.isfinite(by[(d.id, FULL)]["f1"]) and np.isfinite(by[(d.id, baseline)]["f1"])]
    for ds in DATASETS:
        a, c = by[(ds.id, baseline)], by[(ds.id, FULL)]
        if ds.id in done:
            best = max(a["f1"], c["f1"])
            bold = lambda r: f"\\textbf{{{r['f1']:.1f}}}" if r["f1"] == best else f"{r['f1']:.1f}"  # noqa: E731
            lines.append(f"{ds.name} & {bold(c)} & {bold(a)} & ${c['f1'] - a['f1']:+.1f}$ \\\\")
        else:
            cell = lambda r: "--" if not np.isfinite(r["f1"]) else f"{r['f1']:.1f}"  # noqa: E731
            lines.append(f"{ds.name} & {cell(c)} & {cell(a)} & -- \\\\")
    if done:
        mean = lambda m: np.mean([by[(d, m)]["f1"] for d in done])  # noqa: E731
        wins_full = sum(by[(d, FULL)]["f1"] > by[(d, baseline)]["f1"] for d in done)
        top = max(mean(baseline), mean(FULL))
        fmt = lambda m: f"\\textbf{{{mean(m):.1f}}}" if mean(m) == top else f"{mean(m):.1f}"  # noqa: E731
        lines += ["\\midrule",
                  f"Mean ({len(done)} of {len(DATASETS)}) & {fmt(FULL)} & {fmt(baseline)} & "
                  f"${mean(FULL) - mean(baseline):+.1f}$ \\\\",
                  f"Better on & & & {wins_full} \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(no_signed_zero("\n".join(lines)) + "\n")


def no_signed_zero(text: str) -> str:
    """A difference that rounds to zero is written $0.0$, not $-0.0$."""
    return text.replace("$-0.0$", "$0.0$").replace("$+0.0$", "$0.0$")


def fmt_int(x: float) -> str:
    return f"{int(round(x)):,}"


def fmt_k(x: float) -> str:
    """MAC counts as in the paper: 16.2k, 1.19M."""
    return f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:.1f}k"


def variables(rows: list[dict], comparisons: dict, baseline: str, fronts: dict[str, list[str]], out: Path) -> None:
    """Every number the paper text uses, as \\nv{key}. Undefined keys render as a red ?? (see sigconf.tex)."""
    v: dict[str, str] = {}
    by = {(r["dataset"], r["model"]): r for r in rows}
    other = next(m for m in MODELS if m != baseline)
    short = {"liteway-light": "lw", FAST: "mh"}

    # Running example: 3 s at 50 Hz, C = 9 channels, K = 12 classes.
    T, C, K = 150, 9, 12
    ex = {m: COST[m](T, C, K) for m in MODELS}
    cnn = cost.cnn_har(T, C, K)
    for m, c in ex.items():
        v[f"ex/{short[m]}/params"] = fmt_int(c.params)
        v[f"ex/{short[m]}/macs"] = fmt_k(c.macs)
    v["ex/cnn/params"] = f"{cnn.params / 1e3:.1f}k"
    v["ex/cnn/macs"] = fmt_k(cnn.macs)
    v["ex/ratio/params"] = f"{ex[FAST].params / ex['liteway-light'].params:.2f}"
    v["ex/ratio/macs"] = f"{ex[FAST].macs / ex['liteway-light'].macs:.2f}"
    # Per-block costs of MicroHAR are in variables-arch.tex (scripts/paper_arch.py).
    v["ex/lw/projection/params"] = fmt_int(8 * C * 16)  # LITEWAY-Light's shared 1x1 projection, 8C -> 16

    # Per dataset.
    p_values = dict(zip(comparisons, holm([two_sided_p(comparisons[d][other]) for d in comparisons])))
    for ds in DATASETS:
        for m in MODELS:
            r = by[(ds.id, m)]
            if np.isfinite(r["f1"]):
                v[f"{ds.id}/{short[m]}/f1"] = f"{r['f1']:.1f}"
            v[f"{ds.id}/{short[m]}/params"] = fmt_int(r["params"])
            v[f"{ds.id}/{short[m]}/macs"] = fmt_k(r["macs"])
        if ds.id in comparisons:
            low, high = np.percentile(comparisons[ds.id][other], [2.5, 97.5])
            delta = by[(ds.id, other)]["f1"] - by[(ds.id, baseline)]["f1"]
            v[f"{ds.id}/delta"] = f"${delta:+.1f}$"
            v[f"{ds.id}/ci"] = f"[${100 * low:+.1f}$, ${100 * high:+.1f}$]"
            p = p_values[ds.id]
            v[f"{ds.id}/p"] = "<0.001" if p < 0.001 else f"{p:.3f}"
        ratio_p = by[(ds.id, other)]["params"] / by[(ds.id, baseline)]["params"]
        ratio_m = by[(ds.id, other)]["macs"] / by[(ds.id, baseline)]["macs"]
        v[f"{ds.id}/ratio/params"] = f"{ratio_p:.2f}"
        v[f"{ds.id}/ratio/macs"] = f"{ratio_m:.2f}"

    # Summary over finished datasets.
    done = list(comparisons)
    v["n/datasets"] = str(len(DATASETS))
    v["n/done"] = str(len(done))
    v["n/pending"] = str(len(DATASETS) - len(done))
    if done:
        for m in MODELS:
            v[f"mean/{short[m]}/f1"] = f"{np.mean([by[(d, m)]['f1'] for d in done]):.1f}"
        v["mean/delta"] = f"${np.mean([by[(d, other)]['f1'] - by[(d, baseline)]['f1'] for d in done]):+.1f}$"
        wins = [d for d in done if by[(d, other)]["f1"] > by[(d, baseline)]["f1"]]
        v["n/wins"] = str(len(wins))
        v["n/losses"] = str(len(done) - len(wins))
        significant = [d for d in done if p_values[d] < 0.05]
        names = {ds.id: ds.name for ds in DATASETS}
        v["n/significant"] = str(len(significant))
        v["n/nonsignificant"] = str(len(done) - len(significant))
        for m in MODELS:  # spread over seeds, mean over datasets
            v[f"mean/{short[m]}/sd"] = f"{np.mean([by[(d, m)]['f1_sd'] for d in done]):.1f}"
        v["mean/full/sd"] = f"{np.mean([by[(d, FULL)]['f1_sd'] for d in done]):.1f}"  # MicroHAR's seed spread
        v["n/lower/sd"] = str(sum(by[(d, other)]["f1_sd"] < by[(d, baseline)]["f1_sd"] for d in done))
        v["significant/names"] = ", ".join(names[d] for d in significant) or "none"
        delta = {d: by[(d, other)]["f1"] - by[(d, baseline)]["f1"] for d in done}
        for sign, label in ((1, "wins"), (-1, "losses")):
            sig = [d for d in significant if sign * delta[d] > 0]
            v[f"n/significant/{label}"] = str(len(sig))
            v[f"significant/{label}/names"] = ", ".join(names[d] for d in sig) or "none"
        for label, pick in (("gain", max), ("loss", min)):
            d = pick(delta, key=delta.get)
            v[f"largest/{label}/dataset"] = names[d]
            v[f"largest/{label}/delta"] = f"${delta[d]:+.1f}$"
        # Channel groups as in HARena: fewer than 9 channels vs 9 or more.
        channels = {ds.id: ds.C for ds in DATASETS}
        for label, members in (("few", [d for d in done if channels[d] < 9]),
                               ("many", [d for d in done if channels[d] >= 9])):
            if members:
                v[f"group/{label}/n"] = str(len(members))
                v[f"group/{label}/wins"] = str(sum(delta[d] > 0 for d in members))
                v[f"group/{label}/delta"] = f"${np.mean([delta[d] for d in members]):+.1f}$"

    # Summary table and Pareto figure: geometric means relative to MicroHAR (REFERENCE), front members. gm/mh/... is
    # MicroHAR relative to LITEWAY-Light, the inverse of gm/lw/... (same datasets, so exact).
    rel = relative(rows, REFERENCE)
    tags = {"liteway-light": "lw", "liteway": "lwfull", "tinierhar": "tinier", "cnn-har": "cnn", "tinyhar": "tiny",
            "mlp-har": "mlp", "random-forest": "rf", FULL: "full"}
    ratio_text = lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}"  # noqa: E731
    for m, tag in tags.items():
        for key, name in (("params", "params"), ("macs", "macs"), ("latency_tflm", "latency"), ("ram_tflm", "ram"),
                          ("flash_tflm", "flash")):
            if np.isfinite(rel[m][key]):
                v[f"gm/{tag}/{name}"] = ratio_text(rel[m][key])
                v[f"gm/{tag}/{name}/n"] = str(rel[m][f"{key}/n"])
                if m == baseline:
                    v[f"gm/mh/{name}"] = ratio_text(1 / rel[m][key])
    # The same geometric means relative to MicroHAR-Full instead of MicroHAR (abstract, introduction):
    # gmfull/<tag>/<cost> is the baseline's cost as a multiple of MicroHAR-Full's, on the datasets where it fits.
    rel_full = relative(rows, FULL)
    for m, tag in {**tags, REFERENCE: "mh"}.items():
        if m == FULL:
            continue
        for key, name in (("latency_tflm", "latency"), ("ram_tflm", "ram"), ("flash_tflm", "flash"),
                          ("params", "params"), ("macs", "macs")):
            if np.isfinite(rel_full[m][key]):
                v[f"gmfull/{tag}/{name}"] = ratio_text(rel_full[m][key])
    # LITEWAY-Light as released against MicroHAR exported without the memory layout, so neither model uses it.
    direct = "micro-har-direct+" + FULL.split("+", 1)[1]
    v["gmfull/lw/latency/direct"] = ratio_text(geomean(
        tflm_result("liteway-light", d.id, as_released=True)["latency_tflm"] / tflm_result(direct, d.id)["latency_tflm"]
        for d in DATASETS))
    # What folding does to each baseline (findings 18): geometric mean of folded / as released, where both fit.
    for m, tag in tags.items():
        if m in FOLDED:
            for key, name in (("latency_tflm", "latency"), ("ram_tflm", "ram"), ("flash_tflm", "flash")):
                v[f"fold/{tag}/{name}"] = f"{geomean(tflm_result(m, d.id)[key] / tflm_result(m, d.id, as_released=True)[key] for d in DATASETS if np.isfinite(tflm_result(m, d.id)[key] / tflm_result(m, d.id, as_released=True)[key])):.2f}"
    # CNN-HAR is slower when folded (findings 18.1), so it stays as released: the ratio for the text.
    v["fold/cnn/latency"] = f"{geomean(tflm_result('cnn-har-fold', d.id)['latency_tflm'] / tflm_result('cnn-har', d.id)['latency_tflm'] for d in DATASETS if np.isfinite(tflm_result('cnn-har-fold', d.id)['latency_tflm'] / tflm_result('cnn-har', d.id)['latency_tflm'])):.2f}"
    v["gmfull/lw/latency/released"] = ratio_text(geomean(
        tflm_result("liteway-light", d.id, as_released=True)["latency_tflm"] / by[(d.id, FULL)]["latency_tflm"]
        for d in DATASETS))
    # Int8 post-training quantization (tables/ptq.tex): mean change per model over the datasets where its int8 model
    # runs (absolute value, the text says "loses"), the datasets where it fails, and the int8 means on all 16.
    int8 = ptq_results()
    dq = ptq_delta(rows, int8)
    for m, tag in {**tags, REFERENCE: "mh"}.items():
        if dq[m][1] == 0:
            continue  # no PTQ results yet (MicroHAR-Full until mcu/ptq/run.py has run on it)
        v[f"ptq/{tag}/drop"] = f"{-dq[m][0]:.1f}"
        v[f"ptq/{tag}/n"] = str(dq[m][1])
        v[f"ptq/{tag}/fail/n"] = str(len(DATASETS) - dq[m][1])
        if dq[m][1] == len(DATASETS):
            v[f"ptq/{tag}/int8"] = f"{np.mean([int8[(m, d.id)] for d in DATASETS]):.1f}"
    v["ptq/calibration"] = "256"  # CALIBRATION in mcu/ptq/run.py
    v["ptq/check"] = "200"  # CONVERSION_CHECK in mcu/ptq/worker.py, every fold agreed (fp32_tflite_agree = 1)
    rel_int8 = {m: sum(1 for d in DATASETS if (m, d.id) in int8 and by[(d.id, m)]["tflm_status"] == "ok")
                for m in ("tinyhar", "tinierhar")}
    v["ptq/tiny/fitrun/n"], v["ptq/tinier/fitrun/n"] = str(rel_int8["tinyhar"]), str(rel_int8["tinierhar"])
    v["ptq/tinier/fail"] = ", ".join(d.name for d in DATASETS if ("tinierhar", d.id) not in int8)
    neural_all = [m for m in FIGURE_MODELS if m not in ("random-forest", FULL) and dq[m][1] == len(DATASETS)]
    v["ptq/mh/rank"] = str(sorted(neural_all, key=lambda m: -dq[m][0]).index(REFERENCE) + 1)
    v["ptq/neural/all/n"] = str(len(neural_all))
    worse = lambda a, b: sum(int8[(a, d.id)] < int8[(b, d.id)] for d in DATASETS)  # noqa: E731
    v["ptq/mh/better/lw/n"] = str(worse("liteway-light", REFERENCE))
    v["ptq/mh/better/lwfull/n"] = str(worse("liteway", REFERENCE))
    v["ptq/mh/minus/lw"] = f"{np.mean([int8[(REFERENCE, d.id)] - int8[('liteway-light', d.id)] for d in DATASETS]):.1f}"
    # MicroHAR-Full after int8: its lead over LITEWAY-Light, and its rank among all models whose int8 model runs on every
    # dataset (the baselines of neural_all, the forest, and MicroHAR).
    if dq[FULL][1] == len(DATASETS):
        v["ptq/full/minus/lw"] = f"{np.mean([int8[(FULL, d.id)] - int8[('liteway-light', d.id)] for d in DATASETS]):.1f}"
        v["ptq/full/better/lw/n"] = str(worse("liteway-light", FULL))
        pool = neural_all + ["random-forest", FULL]
        ranked = sorted(pool, key=lambda m: -np.mean([int8[(m, d.id)] for d in DATASETS]))
        v["ptq/full/rank"], v["ptq/full/pool/n"] = str(ranked.index(FULL) + 1), str(len(pool))
    best_int8 = max(neural_all + ["random-forest"], key=lambda m: np.mean([int8[(m, d.id)] for d in DATASETS]))
    v["ptq/best"] = FIGURE_MODELS[best_int8]
    usc = {m: int8[(m, "usc_had")] - by[("usc_had", m)]["f1"] for m in (REFERENCE, "liteway-light")}
    v["ptq/usc/mh/drop"], v["ptq/usc/lw/drop"] = f"{-usc[REFERENCE]:.1f}", f"{-usc['liteway-light']:.1f}"

    # Macro-F1 of every baseline against MicroHAR (all 16 datasets, 3 seeds each): mean, mean difference, datasets on
    # which the baseline is better, and the best mean of all models.
    f1 = {m: {d.id: by[(d.id, m)]["f1"] for d in DATASETS} for m in FIGURE_MODELS}
    if all(np.isfinite(x) for m in f1 for x in f1[m].values()):
        for m, tag in tags.items():
            v[f"mean/{tag}/f1"] = f"{np.mean(list(f1[m].values())):.1f}"
            v[f"vsmh/{tag}/delta"] = f"${np.mean([f1[m][d] - f1[REFERENCE][d] for d in f1[m]]):+.1f}$"
            v[f"vsmh/{tag}/better"] = str(sum(f1[m][d] > f1[REFERENCE][d] for d in f1[m]))
            v[f"vsmh/{tag}/worse"] = str(sum(f1[m][d] < f1[REFERENCE][d] for d in f1[m]))
            v[f"vsmh/{tag}/gap"] = f"{abs(np.mean([f1[m][d] - f1[REFERENCE][d] for d in f1[m]])):.1f}"
        means = {m: np.mean(list(x.values())) for m, x in f1.items() if m != FULL}
        top = max(means, key=means.get)
        # MicroHAR-Full against every baseline: mean difference and datasets where it is better.
        full_mean = np.mean(list(f1[FULL].values()))
        v["mean/full/rank"] = str(sorted(list(means.values()) + [full_mean], reverse=True).index(full_mean) + 1)
        v["mean/full/best/gap"] = f"{full_mean - means[top]:+.1f}"
        for m, tag in tags.items():
            if m != FULL:
                v[f"vsfull/{tag}/delta"] = f"${np.mean([f1[FULL][d] - f1[m][d] for d in f1[m]]):+.1f}$"
                v[f"vsfull/{tag}/better"] = str(sum(f1[FULL][d] > f1[m][d] for d in f1[m]))
        v["mean/best/model"], v["mean/best/f1"] = FIGURE_MODELS[top], f"{means[top]:.1f}"
        v["mean/mh/rank"] = str(sorted(means.values(), reverse=True).index(means[REFERENCE]) + 1)
        v["mean/f1/range"] = f"{max(list(means.values()) + [full_mean]) - min(means.values()):.1f}"
        v["mean/best/gap"] = f"{means[top] - means[REFERENCE]:.1f}"
        # The same difference on the datasets where the baseline fits the board, which its Pareto point averages.
        for m, tag in tags.items():
            fit = [d.id for d in DATASETS if by[(d.id, m)]["tflm_status"] == "ok"]
            if fit:
                v[f"vsmh/{tag}/fit/delta"] = f"${np.mean([f1[m][d] - f1[REFERENCE][d] for d in fit]):+.1f}$"
                v[f"vsfull/{tag}/fit/delta"] = f"${np.mean([f1[FULL][d] - f1[m][d] for d in fit]):+.1f}$"
            # The same in int8, on the datasets where the baseline fits and its int8 model runs (paper Sec. 6.3), with the
            # float difference on exactly these datasets.
            run = [d for d in fit if (m, d) in int8]
            if run and m != FULL:
                v[f"ptq/fit/{tag}/n"] = str(len(run))
                v[f"ptq/fit/{tag}/delta"] = f"${np.mean([int8[(FULL, d)] - int8[(m, d)] for d in run]):+.1f}$"
                v[f"ptq/fit/{tag}/float"] = f"${np.mean([f1[FULL][d] - f1[m][d] for d in run]):+.1f}$"
        # MicroHAR against each baseline over the datasets (float): Wilcoxon signed-rank test on the dataset means, Holm
        # correction over the baselines (findings 17). sig/... lists the baselines by outcome at 5 %.
        others = [m for m in SHOWN if m != FULL]
        raw = {m: wilcoxon([f1[FULL][d] - f1[m][d] for d in f1[m]]).pvalue for m in others}
        adjusted, running = {}, 0.0
        for i, m in enumerate(sorted(others, key=raw.get)):
            running = max(running, (len(others) - i) * raw[m])
            adjusted[m] = min(1.0, running)
            v[f"sig/{tags[m]}/p"] = "<0.001" if adjusted[m] < 0.001 else f"{adjusted[m]:.3f}"
        for label, names_ in (("yes", [FIGURE_MODELS[m] for m in others if adjusted[m] < 0.05]),
                              ("no", [FIGURE_MODELS[m] for m in others if adjusted[m] >= 0.05])):
            v[f"sig/{label}/names"] = ", ".join(names_[:-1]) + ", and " + names_[-1] if len(names_) > 2 else " and ".join(names_)
            v[f"sig/{label}/n"] = str(len(names_))
    # MicroHAR against the other neural models per dataset (Sec. 6.4, introduction, discussion): the cheapest other
    # neural model's cost as a multiple of MicroHAR's (range over datasets, where it fits), the datasets on which
    # MicroHAR is the cheapest, and how much smaller the cheapest other is where it is not (in %).
    neural = [m for m in FIGURE_MODELS if m not in ("random-forest",) + OURS]
    for key, name in (("latency_tflm", "latency"), ("ram_tflm", "ram"), ("flash_tflm", "flash")):
        nxt = [min(by[(d.id, m)][key] for m in neural if np.isfinite(by[(d.id, m)][key])) / by[(d.id, REFERENCE)][key]
               for d in DATASETS]
        v[f"nn/{name}/next/min"], v[f"nn/{name}/next/max"] = f"{min(nxt):.2f}", f"{max(nxt):.2f}"
        v[f"nn/{name}/lowest/n"] = str(sum(x > 1 for x in nxt))
        v[f"nn/{name}/excess/max"] = f"{100 * (1 - min(nxt)):.0f}" if min(nxt) < 1 else "0"
    # MicroHAR-Full against every other neural model, MicroHAR included: datasets where its peak RAM and flash are the
    # lowest, and its RAM and flash relative to MicroHAR (range over datasets).
    for key, name in (("ram_tflm", "ram"), ("flash_tflm", "flash")):
        others = neural + [REFERENCE]
        v[f"full/{name}/lowest/n"] = str(sum(
            by[(d.id, FULL)][key] < min(by[(d.id, m)][key] for m in others if np.isfinite(by[(d.id, m)][key]))
            for d in DATASETS))
        r = [by[(d.id, FULL)][key] / by[(d.id, REFERENCE)][key] for d in DATASETS]
        v[f"full/{name}/min"], v[f"full/{name}/max"] = f"{min(r):.2f}", f"{max(r):.2f}"
    r = [by[(d.id, FULL)]["latency_tflm"] / by[(d.id, REFERENCE)]["latency_tflm"] for d in DATASETS]
    v["full/latency/min"], v["full/latency/max"] = f"{min(r):.2f}", f"{max(r):.2f}"
    v["full/ms/max"] = f"{max(by[(d.id, FULL)]['latency_tflm'] for d in DATASETS):.0f}"
    v["full/ms/min"] = f"{min(by[(d.id, FULL)]['latency_tflm'] for d in DATASETS):.1f}"
    for key, name in (("ram_tflm", "arena"), ("flash_tflm", "flash/kb")):
        x = [by[(d.id, FULL)][key] for d in DATASETS]
        v[f"full/{name}/min"], v[f"full/{name}/max"] = f"{min(x):.1f}", f"{max(x):.1f}"
    # Datasets on which each model fits and meets the budget, and the neural models that do so on every dataset.
    for m, tag in {**tags, REFERENCE: "mh"}.items():
        v[f"intime/{tag}/n"] = str(sum(by[(d.id, m)]["tflm_status"] == "ok" and by[(d.id, m)]["latency_tflm"] <= BUDGET_MS
                                       for d in DATASETS))
    everywhere = [m for m in neural + [REFERENCE] if v[f"intime/{ {**tags, REFERENCE: 'mh'}[m] }/n"] == str(len(DATASETS))]
    if everywhere != [REFERENCE]:
        raise SystemExit(f"neural models in time on every dataset: {everywhere}, the text says only MicroHAR")
    rf = [by[(d.id, "random-forest")]["flash_tflm"] > by[(d.id, REFERENCE)]["flash_tflm"] for d in DATASETS]
    v["rf/flash/larger/n"] = str(sum(rf))
    for key, name in (("latency_tflm", "latency"), ("ram_tflm", "ram"), ("flash_tflm", "flash")):
        members = fronts[key]
        names = ["the random forest" if m == "random-forest" else FIGURE_MODELS[m] for m in FIGURE_MODELS if m in members]
        v[f"pareto/{name}/front"] = " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + ", and " + names[-1]
        v[f"pareto/{name}/front/n"] = str(len(members))
    # Do MACs rank the deployed models by latency? Spearman correlation between MACs and measured TFLM latency of the
    # neural models within each dataset (those that fit), averaged over datasets (Sec. 6.2).
    from scipy.stats import spearmanr
    rhos, sizes = [], []
    for d in DATASETS:
        ms = [m for m in SHOWN if m != "random-forest"
              and np.isfinite(by[(d.id, m)]["macs"]) and np.isfinite(by[(d.id, m)]["latency_tflm"])]
        if len(ms) >= 3:
            rhos.append(spearmanr([by[(d.id, m)]["macs"] for m in ms], [by[(d.id, m)]["latency_tflm"] for m in ms])[0])
            sizes.append(len(ms))
    v["macrank/rho"] = f"{np.mean(rhos):.2f}"
    v["macrank/rho/min"], v["macrank/rho/max"] = f"{min(rhos):.2f}", f"{max(rhos):.2f}"
    v["macrank/n"] = str(len(rhos))
    v["macrank/models/min"], v["macrank/models/max"] = str(min(sizes)), str(max(sizes))
    # Pairs of models on the same dataset that MACs order opposite to the measured latency, and how many of them are
    # MicroHAR against LITEWAY-Light.
    bad = total = bad_lw = 0
    for d in DATASETS:
        ms = [m for m in SHOWN if m != "random-forest"
              and np.isfinite(by[(d.id, m)]["macs"]) and np.isfinite(by[(d.id, m)]["latency_tflm"])]
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                ra, rb = by[(d.id, a)], by[(d.id, b)]
                total += 1
                if (ra["macs"] - rb["macs"]) * (ra["latency_tflm"] - rb["latency_tflm"]) < 0:
                    bad += 1
                    bad_lw += {a, b} == {FULL, "liteway-light"}
    v["macrank/pairs/n"], v["macrank/pairs/wrong"], v["macrank/pairs/wrong/lw"] = str(total), str(bad), str(bad_lw)
    v["pareto/models/n"] = str(sum(bool(rel[m]["latency_tflm/points"]) for m in SHOWN))
    # Datasets behind each model's point in the Pareto figure (finished runs on which it also fits the board).
    v["pareto/datasets/min"] = str(min(len(rel[m]["latency_tflm/points"]) for m in FIGURE_MODELS
                                       if rel[m]["latency_tflm/points"]))
    v["board/arena/kb"] = f"{arena_capacity_kb():.0f}"
    v["board/budget/s"] = f"{BUDGET_MS / 1000:.1f}"

    # Cost ratios over all datasets (costs do not need finished runs).
    names = {ds.id: ds.name for ds in DATASETS}
    for key in ("params", "macs", "latency"):
        ratios = {ds.id: by[(ds.id, other)][key] / by[(ds.id, baseline)][key] for ds in DATASETS}
        lo, hi = min(ratios, key=ratios.get), max(ratios, key=ratios.get)
        v[f"ratio/{key}/min"] = f"{ratios[lo]:.2f}"
        v[f"ratio/{key}/min/dataset"] = names[lo]
        v[f"ratio/{key}/max"] = f"{ratios[hi]:.2f}"
        v[f"ratio/{key}/max/dataset"] = names[hi]
        v[f"ratio/{key}/median"] = f"{np.median(list(ratios.values())):.2f}"
        below = sum(r < 1 for r in ratios.values())
        v[f"ratio/{key}/n/below"] = str(below)

    def tex(value: str) -> str:
        return no_signed_zero(value.replace("<", "$<$").replace("%", "\\%"))

    lines = ["% Generated by micro-har/scripts/paper_results.py. Do not edit by hand.",
             "% Use as \\nv{key}, e.g. \\nv{hapt/nh/f1}. Keys: dataset ids as in whar-datasets, lw = LITEWAY-Light,",
             "% mh = MicroHAR, ex = running example (3 s at 50 Hz, C = 9, K = 12)."]
    lines += [f"\\nvdef{{{k}}}{{{tex(val)}}}" for k, val in v.items()]
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--baseline", default="liteway-light")
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    rows, comparisons = collect(args.runs_dir, seeds, args.baseline, args.n_boot)
    with (args.paper_dir / "figures" / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.paper_dir / "figures" / "results.pdf")
    table(rows, comparisons, args.baseline, args.paper_dir / "tables" / "results.tex")
    summary(rows, TABLE_REFERENCE, args.paper_dir / "tables" / "summary.tex")
    ptq_table(rows, args.paper_dir / "tables" / "ptq.tex")
    fold_table(args.paper_dir / "tables" / "fold.tex")
    fronts = pareto(rows, TABLE_REFERENCE, args.paper_dir / "figures" / "pareto.pdf")
    variables(rows, comparisons, args.baseline, fronts, args.paper_dir / "variables.tex")
    print(f"{len(comparisons)} of {len(DATASETS)} datasets finished for every model: {', '.join(comparisons)}")


if __name__ == "__main__":
    main()
