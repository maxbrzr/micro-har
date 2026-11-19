"""Results figure and table for the MicroHAR paper.

Collects, for each benchmark dataset and model, pooled macro-F1 over the finished seeds, parameters and MACs
(nano_har.cost, BatchNorm excluded), MCU latency estimated with the per-kernel latency model
(nano_har.latency, kernels only), and the measured latency of the complete int8 TFLM deployment on the nRF5340
(mcu/tflm_results, shown in the figure). Writes

    <paper>/figures/results.pdf     2 rows x 8 datasets; per dataset: macro-F1, measured latency, peak RAM
    <paper>/tables/results.tex      macro-F1 per dataset with the paired subject bootstrap against the baseline
    <paper>/tables/summary.tex      one row per model: mean macro-F1, cost as geometric mean relative to the baseline,
                                    datasets that fit and meet the budget
    <paper>/figures/pareto.pdf      macro-F1 difference against relative latency and peak RAM, Pareto fronts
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

from nano_har import cost  # noqa: E402
from nano_har import latency as latency_model  # noqa: E402
from nano_har.benchmark import DATASETS  # noqa: E402
from nano_har.evaluate import Run, check_comparable, holm, load_run, paired_bootstrap, two_sided_p  # noqa: E402
from nano_har.metrics import macro_f1  # noqa: E402
from nano_har.train import run_name  # noqa: E402


# The paper's MicroHAR is `micro-har`. The earlier version (`nano-har`) is not part of the results.
MODELS = {"liteway-light": "LITEWAY-Light", "micro-har": "MicroHAR"}
COST = {"liteway-light": cost.liteway_light, "micro-har": cost.micro_har}
LATENCY = {"liteway-light": latency_model.liteway_ms, "micro-har": latency_model.micro_har_ms}
# Every model of the results figure (Sec. 5.2 baselines), in plotting order. Models without finished runs are shown as
# pending, a missing cost model, latency estimate or deployment as n/a. CNN-HAR's
# estimate leaves out LocalResponseNorm (no int8 kernel), a lower bound. The table and the text compare MODELS only.
FIGURE_MODELS = {"random-forest": "Random forest", "cnn-har": "CNN-HAR", "tinyhar": "TinyHAR", "mlp-har": "MLP-HAR",
                 "tinierhar": "TinierHAR", "liteway": "LITEWAY", "liteway-light": "LITEWAY-Light", "micro-har": "MicroHAR"}
# One distinct hue per baseline, two blues for the LITEWAY family, orange for MicroHAR (same order as above).
PALETTE = ["#e6d9a8", "#c4b3e0", "#8fcfc6", "#f2a7b8", "#a9d39e", "#c7d6ea", "#6f93c7", "#e08a3c"]
COST["cnn-har"] = cost.cnn_har
COST["tinyhar"] = cost.tiny_har
COST["mlp-har"] = cost.mlp_har
COST["tinierhar"] = cost.tinierhar
COST["liteway"] = cost.liteway
LATENCY["cnn-har"] = latency_model.cnn_har_ms
# Arrows: higher is better (F1), lower is better (costs). The row labels are rotated by 90 degrees, so a right
# arrow points up and a left arrow points down.
METRICS = [("f1", r"Macro-F1 (%) $\rightarrow$"), ("latency_tflm", r"Latency (ms) $\leftarrow$"),
           ("ram_tflm", r"Peak RAM (KB) $\leftarrow$")]
# Board limits drawn into the cost panels: the real-time budget (half of the 3 s window, Sec. 5.4) and the tensor
# arena of HARena's firmware (what a model can use of the 512 KB of RAM).
BUDGET_MS = 1500.0
# Measured latency of the complete int8 TFLM deployment on the nRF5340 (mcu/tflm/run.py, findings 8.6). The latency
# model estimate ("latency") stays in the CSV and the text's kernel-level ratios.
TFLM_RESULTS = Path(__file__).resolve().parents[1] / "mcu" / "tflm_results" / "main" / "experiments"


def tflm_result(model: str, dataset: str) -> dict:
    """Mean ms, used arena (KB), flash (KB) and status; status "does not fit" when the deployment exceeds the board's RAM or
    flash, "n/a" without a deployment."""
    path = TFLM_RESULTS / model / f"{dataset}.json"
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
                "macs": c.macs if c else np.nan, "params": c.params if c else np.nan,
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
    fig = plt.figure(figsize=(7.0, 4.6))
    outer = fig.add_gridspec(n_rows, n_cols, hspace=0.09, wspace=0.22)
    by = {(r["dataset"], r["model"]): r for r in rows}
    models = list(FIGURE_MODELS)
    limits = {"latency_tflm": BUDGET_MS, "ram_tflm": arena_capacity_kb()}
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
            low = min(finite) / 4 if log else 0
            if log:
                ax.set_yscale("log")

            def value_text(v: float) -> str:
                return f"{v:.1f}" if key == "f1" else human(v)

            # Best per panel (highest macro-F1, lowest cost), in bold. Ties at the printed precision are all marked.
            best = value_text(max(finite) if key == "f1" else min(finite)) if finite else None
            for x, (m, v, e) in enumerate(zip(models, values, errors)):
                if np.isfinite(v):
                    is_best = value_text(v) == best
                    ax.bar(x, v, width=0.75, color=palette[m], edgecolor="black", linewidth=0.9 if is_best else 0.3,
                           yerr=e if np.isfinite(e) else None, error_kw={"elinewidth": 0.4, "capsize": 0})
                    ax.text(x, low * 1.3 if log else (v * 0.04 if key != "f1" else 2), value_text(v), rotation=90, ha="center",
                            va="bottom", fontsize=3.6, fontweight="bold" if is_best else "normal")
                else:
                    note = "pending" if key == "f1" else by[(ds.id, m)]["tflm_status"]
                    ax.text(x, low * 1.3 if log else top * 0.05, note, rotation=90, ha="center",
                            va="bottom", fontsize=3.6, color="0.45")
            if key in limits:
                ax.axhline(limits[key], color="#b2182b", linewidth=0.5, linestyle=(0, (3, 2)), zorder=0)
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.set_ylim(low, 100 if key == "f1" else top * (3 if log else 1.15))
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=4.2, length=1.5, pad=1)
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=3) if log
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
    cols = (len(models) + 1) // 2  # two rows, read left to right (matplotlib fills column by column)
    handles = [handles[r * cols + c] for c in range(cols) for r in range(2) if r * cols + c < len(handles)]
    fig.legend(handles=handles, loc="lower center", ncol=cols, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.005), columnspacing=1.2, handlelength=1.4)
    fig.subplots_adjust(left=0.045, right=0.997, top=0.968, bottom=0.075)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


COST_KEYS = ("params", "macs", "latency_tflm", "ram_tflm", "flash_tflm")
# Reference of the summary table and the Pareto figure: costs of every other model as multiples of MicroHAR's on the
# same datasets (MicroHAR fits on all of them).
REFERENCE = "micro-har"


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
    it for every other model, on the datasets where that model fits. Fits and In time: datasets on which the
    deployment fits the board and also meets the real-time budget. Bold: best per column."""
    n = len(DATASETS)
    stats = relative(rows, reference)
    absolute = {"params": human, "macs": human, "latency_tflm": lambda x: f"{x:.1f}" if x < 100 else f"{x:,.0f}",
                "ram_tflm": lambda x: f"{x:.1f}" if x < 100 else f"{x:.0f}", "flash_tflm": lambda x: f"{x:.0f}"}

    def ratio(x: float) -> str:
        return f"{x:.2f}$\\times$" if x < 10 else f"{x:.0f}$\\times$"

    cols = [("F1", "f1", max), ("Params", "params", min), ("MACs", "macs", min), ("Lat.", "latency_tflm", min),
            ("RAM", "ram_tflm", min), ("Flash", "flash_tflm", min), ("Fits", "fit", max), ("In time", "budget", max)]
    # Compare in units of the reference: 1 for the reference itself.
    unit = lambda m, key: 1.0 if (m == reference and key in COST_KEYS) else stats[m][key]  # noqa: E731
    lines = []
    for m, name in FIGURE_MODELS.items():
        cells = []
        for _, key, better in cols:
            x = stats[m][key]
            if not np.isfinite(x):
                cells.append("pending" if key == "f1" else "--")
                continue
            if key in COST_KEYS:
                text = (absolute[key](x) if m == reference else ratio(x)).replace(",", "{,}")
            else:
                text = f"{x:.1f}" if key == "f1" else f"{x:.0f}"
            values = [unit(o, key) for o in FIGURE_MODELS if np.isfinite(stats[o][key])]
            best = better(values)
            cells.append(f"\\textbf{{{text}}}" if np.isclose(unit(m, key), best, rtol=1e-9) else text)
        lines.append(f"    {name} & " + " & ".join(cells) + " \\\\")
    out.write_text("\n".join([
        "% Generated by nano-har/scripts/paper_results.py. Do not edit by hand.",
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrr@{}}",
        "  \\toprule",
        f"  & & & & \\multicolumn{{3}}{{c}}{{nRF5340}} & \\multicolumn{{2}}{{c}}{{of {n}}} \\\\",
        "  \\cmidrule(lr){5-7}\\cmidrule(l){8-9}",
        "  Model & " + " & ".join(h for h, *_ in cols) + " \\\\",
        "  \\midrule",
        *lines,
        "  \\bottomrule",
        "\\end{tabular*}",
        "",
    ]))


def pareto(rows: list[dict], reference: str, out: Path) -> dict[str, list[str]]:
    """figures/pareto.pdf: macro-F1 difference against latency and against peak RAM, both relative to the reference
    on the same dataset. Small points: one per model and dataset where the model fits and its runs are finished.
    Large markers: geometric mean of the cost ratio and mean F1 difference over those datasets. Dotted: Pareto front of
    the large markers. Returns the front members per cost."""
    stats = relative(rows, reference)
    palette = dict(zip(FIGURE_MODELS, sns.color_palette(PALETTE)))
    sns.set_theme(style="ticks", context="paper", font_scale=0.62)
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True)
    fronts = {}
    for ax, (key, label) in zip(axes, (("latency_tflm", "Latency"), ("ram_tflm", "Peak RAM"))):
        agg = {}
        for m in FIGURE_MODELS:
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
        ticks = (1, 2, 3, 4, 5, 10) if high / low < 12 else (0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([t for t in ticks if low <= t <= high]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}$\\times$"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"{label} relative to {FIGURE_MODELS[reference]} $\\leftarrow$", fontsize=5.5, labelpad=1.5)
        ax.tick_params(labelsize=5, length=1.5, pad=1)
        sns.despine(ax=ax)
    axes[0].set_ylabel("Macro-F1 difference (points) $\\rightarrow$", fontsize=5.5, labelpad=1.5)
    shown = [m for m in FIGURE_MODELS if stats[m]["latency_tflm/points"] or stats[m]["ram_tflm/points"]]
    handles = [matplotlib.lines.Line2D([], [], marker="D", linestyle="", markersize=3.5, markerfacecolor=palette[m],
                                       markeredgecolor="black", markeredgewidth=0.3, label=FIGURE_MODELS[m]) for m in shown]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(shown), 4), frameon=False, fontsize=5.5,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.2, wspace=0.12)
    fig.savefig(out)
    plt.close(fig)
    return fronts


def table(rows: list[dict], comparisons: dict, baseline: str, out: Path) -> None:
    by = {(r["dataset"], r["model"]): r for r in rows}
    other = next(m for m in MODELS if m != baseline)
    p_values = holm([two_sided_p(comparisons[d][other]) for d in comparisons])
    holm_p = dict(zip(comparisons, p_values))
    cell = lambda r: "--" if not np.isfinite(r["f1"]) else f"{r['f1']:.1f}"  # noqa: E731
    lines = [
        "% Generated by nano-har/scripts/paper_results.py. Do not edit by hand.",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        f"Dataset & {MODELS[baseline]} & {MODELS[other]} & $\\Delta$ & 95\\,\\% CI & Holm $p$ \\\\",
        "\\midrule",
    ]
    for ds in DATASETS:
        a, b = by[(ds.id, baseline)], by[(ds.id, other)]
        if ds.id in comparisons:
            d = comparisons[ds.id][other]
            low, high = np.percentile(d, [2.5, 97.5])
            delta = b["f1"] - a["f1"]
            best = max(a["f1"], b["f1"])
            fa = f"\\textbf{{{a['f1']:.1f}}}" if a["f1"] == best else f"{a['f1']:.1f}"
            fb = f"\\textbf{{{b['f1']:.1f}}}" if b["f1"] == best else f"{b['f1']:.1f}"
            p = holm_p[ds.id]
            lines.append(f"{ds.name} & {fa} & {fb} & ${delta:+.1f}$ & [${100 * low:+.1f}$, ${100 * high:+.1f}$] & "
                         f"{'$<$0.001' if p < 0.001 else f'{p:.3f}'} \\\\")
        else:
            lines.append(f"{ds.name} & {cell(a)} & {cell(b)} & -- & & \\\\")
    done = list(comparisons)
    if done:
        mean = lambda m: np.mean([by[(d, m)]["f1"] for d in done])  # noqa: E731
        wins = sum(by[(d, other)]["f1"] > by[(d, baseline)]["f1"] for d in done)
        mb, mo = f"{mean(baseline):.1f}", f"{mean(other):.1f}"
        top = max(mean(baseline), mean(other))
        mb = f"\\textbf{{{mb}}}" if mean(baseline) == top else mb
        mo = f"\\textbf{{{mo}}}" if mean(other) == top else mo
        lines += ["\\midrule",
                  f"Mean ({len(done)} of {len(DATASETS)}) & {mb} & {mo} & "
                  f"${mean(other) - mean(baseline):+.1f}$ & \\multicolumn{{2}}{{l}}{{{wins} win{'' if wins == 1 else 's'}, "
                  f"{len(done) - wins} loss{'' if len(done) - wins == 1 else 'es'}}} \\\\"]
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
    short = {"liteway-light": "lw", "micro-har": "mh"}

    # Running example: 3 s at 50 Hz, C = 9 channels, K = 12 classes.
    T, C, K = 150, 9, 12
    ex = {m: COST[m](T, C, K) for m in MODELS}
    cnn = cost.cnn_har(T, C, K)
    for m, c in ex.items():
        v[f"ex/{short[m]}/params"] = fmt_int(c.params)
        v[f"ex/{short[m]}/macs"] = fmt_k(c.macs)
    v["ex/cnn/params"] = f"{cnn.params / 1e3:.1f}k"
    v["ex/cnn/macs"] = fmt_k(cnn.macs)
    v["ex/ratio/params"] = f"{ex['micro-har'].params / ex['liteway-light'].params:.2f}"
    v["ex/ratio/macs"] = f"{ex['micro-har'].macs / ex['liteway-light'].macs:.2f}"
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
            "mlp-har": "mlp"}
    ratio_text = lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}"  # noqa: E731
    for m, tag in tags.items():
        for key, name in (("params", "params"), ("macs", "macs"), ("latency_tflm", "latency"), ("ram_tflm", "ram"),
                          ("flash_tflm", "flash")):
            if np.isfinite(rel[m][key]):
                v[f"gm/{tag}/{name}"] = ratio_text(rel[m][key])
                v[f"gm/{tag}/{name}/n"] = str(rel[m][f"{key}/n"])
                if m == baseline:
                    v[f"gm/mh/{name}"] = ratio_text(1 / rel[m][key])
    for key, name in (("latency_tflm", "latency"), ("ram_tflm", "ram")):
        members = fronts[key]
        v[f"pareto/{name}/front"] = ", ".join(FIGURE_MODELS[m] for m in FIGURE_MODELS if m in members)
        v[f"pareto/{name}/front/n"] = str(len(members))
    v["pareto/models/n"] = str(sum(bool(rel[m]["latency_tflm/points"]) for m in FIGURE_MODELS))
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

    lines = ["% Generated by nano-har/scripts/paper_results.py. Do not edit by hand.",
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
    summary(rows, REFERENCE, args.paper_dir / "tables" / "summary.tex")
    fronts = pareto(rows, REFERENCE, args.paper_dir / "figures" / "pareto.pdf")
    variables(rows, comparisons, args.baseline, fronts, args.paper_dir / "variables.tex")
    print(f"{len(comparisons)} of {len(DATASETS)} datasets finished for every model: {', '.join(comparisons)}")


if __name__ == "__main__":
    main()
