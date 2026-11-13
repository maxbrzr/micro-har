"""Results figure and table for the NanoHAR paper.

Collects, for each benchmark dataset and model, pooled macro-F1 over the finished seeds, parameters and MACs
(nano_har.cost, BatchNorm excluded), and MCU latency (data/mcu_latency_3s.csv). Writes

    <paper>/figures/results.pdf     2 rows x 8 datasets; per dataset: macro-F1, MACs, parameters, latency
    <paper>/tables/results.tex      macro-F1 per dataset with the paired subject bootstrap against the baseline
    <paper>/figures/results.csv     every number in the figure
    <paper>/variables.tex           every number the text uses, as \\nv{key}

A dataset counts as finished for a model only when all requested seeds are complete; anything else is shown as
pending. Run from the repo root:

    uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from nano_har import cost  # noqa: E402
from nano_har.benchmark import DATASETS  # noqa: E402
from nano_har.evaluate import Run, check_comparable, holm, load_run, paired_bootstrap, two_sided_p  # noqa: E402
from nano_har.metrics import macro_f1  # noqa: E402
from nano_har.train import run_name  # noqa: E402


MODELS = {"liteway-light": "LITEWAY-Light", "nano-har": "NanoHAR"}
COST = {"liteway-light": cost.liteway_light, "nano-har": cost.nano_har}
METRICS = [("f1", "Macro-F1 (%)"), ("macs", "MACs"), ("params", "Params"), ("latency", "Latency (ms)")]


def human(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.2f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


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


def collect(runs_dir: Path, seeds: list[int], latency_csv: Path, baseline: str, n_boot: int):
    latency = {(r["dataset"], r["model"]): float(r["latency_ms"]) for r in csv.DictReader(latency_csv.open())}
    rows, comparisons = [], {}
    for ds in DATASETS:
        runs = {m: load_runs(runs_dir, m, ds.id, seeds) for m in MODELS}
        for m in MODELS:
            c = COST[m](ds.T, ds.C, ds.K)
            scores = [macro_f1(sum(r.cms.values())) for r in runs[m]] if runs[m] else []
            rows.append({
                "dataset": ds.id, "name": ds.name, "model": m,
                "f1": 100 * np.mean(scores) if scores else np.nan,
                "f1_sd": 100 * np.std(scores, ddof=1) if len(scores) > 1 else np.nan,
                "macs": c.macs, "params": c.params,
                "latency": latency.get((ds.id, m), np.nan),
            })
        if all(runs[m] for m in MODELS):
            check_comparable([r for m in MODELS for r in runs[m]])
            comparisons[ds.id] = {
                m: paired_bootstrap([r.cms for r in runs[baseline]], [r.cms for r in runs[m]], n_boot)
                for m in MODELS if m != baseline
            }
    return rows, comparisons


def plot(rows: list[dict], out: Path) -> None:
    sns.set_theme(style="ticks", context="paper", font_scale=0.62)
    palette = dict(zip(MODELS, sns.color_palette(["#9fb7d6", "#e08a3c"])))
    n_cols, n_rows = 8, len(DATASETS) // 8
    fig = plt.figure(figsize=(7.0, 5.6))
    outer = fig.add_gridspec(n_rows, n_cols, hspace=0.16, wspace=0.55)
    by = {(r["dataset"], r["model"]): r for r in rows}
    models = list(MODELS)
    for i, ds in enumerate(DATASETS):
        inner = outer[i // n_cols, i % n_cols].subgridspec(len(METRICS), 1, hspace=0.12)
        for j, (key, label) in enumerate(METRICS):
            ax = fig.add_subplot(inner[j])
            values = [by[(ds.id, m)][key] for m in models]
            errors = [by[(ds.id, m)]["f1_sd"] if key == "f1" else np.nan for m in models]
            finite = [v for v in values if np.isfinite(v)]
            top = max(finite) if finite else 1.0
            for x, (m, v, e) in enumerate(zip(models, values, errors)):
                if np.isfinite(v):
                    ax.bar(x, v, width=0.75, color=palette[m], edgecolor="black", linewidth=0.3,
                           yerr=e if np.isfinite(e) else None, error_kw={"elinewidth": 0.4, "capsize": 0})
                    text = f"{v:.1f}" if key == "f1" else human(v)
                    ax.text(x, v * 0.04 if key != "f1" else 2, text, rotation=90, ha="center", va="bottom",
                            fontsize=4.6)
                else:
                    ax.text(x, top * 0.05, "pending" if key == "f1" else "n/a", rotation=90, ha="center",
                            va="bottom", fontsize=4.6, color="0.45")
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.set_ylim(0, 100 if key == "f1" else top * 1.15)
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=4.2, length=1.5, pad=1)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda y, _: f"{y:.0f}" if y < 1e3 else human(y)))
            sns.despine(ax=ax)
            if i % n_cols == 0:
                ax.set_ylabel(label, fontsize=4.8, labelpad=1.5)
            if j == 0:
                ax.set_title(ds.name, fontsize=5.6, pad=2)
    handles = [matplotlib.patches.Patch(facecolor=palette[m], edgecolor="black", linewidth=0.3, label=MODELS[m])
               for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=len(models), frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.965, bottom=0.05)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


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
            lines.append(f"{ds.name} & {cell(a)} & {cell(b)} & \\TODO & & \\\\")
    done = list(comparisons)
    if done:
        mean = lambda m: np.mean([by[(d, m)]["f1"] for d in done])  # noqa: E731
        wins = sum(by[(d, other)]["f1"] > by[(d, baseline)]["f1"] for d in done)
        lines += ["\\midrule",
                  f"Mean ({len(done)} of {len(DATASETS)}) & {mean(baseline):.1f} & {mean(other):.1f} & "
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


def block_costs(T: int, C: int, K: int) -> list[tuple[str, int, int]]:
    """(block, parameters, MACs) of the default NanoHAR, measured on the module with forward hooks.

    Parameters count convolution and linear weights and biases (BatchNorm folds away at export). MACs count every
    call, so the fusion layer, applied to both views, is counted twice.
    """
    import torch
    import torch.nn as nn

    from nano_har.model import NanoHAR

    model = NanoHAR(C, K, T).eval()
    owner = {}
    for i, block in enumerate(model.encoder):
        for mod in block.modules():
            owner[mod] = f"encoder{i}"
    for mod in model.fusion.modules():
        owner[mod] = "fusion"
    owner[model.classifier] = "classifier"
    params: dict[str, int] = {}
    macs: dict[str, int] = {}
    for mod, name in owner.items():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            params[name] = params.get(name, 0) + sum(p.numel() for p in mod.parameters())

    def hook(mod, inputs, output):
        if isinstance(mod, nn.Conv2d):
            per_out = mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1]
        else:
            per_out = mod.in_features
        macs[owner[mod]] = macs.get(owner[mod], 0) + output[0].numel() * per_out

    handles = [m.register_forward_hook(hook) for m in owner if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, T, C))
    for h in handles:
        h.remove()
    names = [f"encoder{i}" for i in range(len(model.encoder))] + ["fusion", "classifier"]
    return [(n, params[n], macs[n]) for n in names]


def variables(rows: list[dict], comparisons: dict, baseline: str, out: Path) -> None:
    """Every number the paper text uses, as \\nv{key}. Undefined keys render as a red ?? (see sigconf.tex)."""
    v: dict[str, str] = {}
    by = {(r["dataset"], r["model"]): r for r in rows}
    other = next(m for m in MODELS if m != baseline)
    short = {"liteway-light": "lw", "nano-har": "nh"}

    # Running example: 3 s at 50 Hz, C = 9 channels, K = 12 classes.
    T, C, K = 150, 9, 12
    ex = {m: COST[m](T, C, K) for m in MODELS}
    cnn = cost.cnn_har(T, C, K)
    for m, c in ex.items():
        v[f"ex/{short[m]}/params"] = fmt_int(c.params)
        v[f"ex/{short[m]}/macs"] = fmt_k(c.macs)
    v["ex/cnn/params"] = f"{cnn.params / 1e3:.1f}k"
    v["ex/cnn/macs"] = fmt_k(cnn.macs)
    v["ex/ratio/params"] = f"{ex['nano-har'].params / ex['liteway-light'].params:.2f}"
    v["ex/ratio/macs"] = f"{ex['nano-har'].macs / ex['liteway-light'].macs:.2f}"
    blocks = block_costs(T, C, K)
    assert sum(p for _, p, _ in blocks) == ex["nano-har"].params, "hooked parameters disagree with nano_har.cost"
    assert sum(m for _, _, m in blocks) == ex["nano-har"].macs, "hooked MACs disagree with nano_har.cost"
    for name, p, m in blocks:
        v[f"ex/{name}/params"] = fmt_int(p)
        v[f"ex/{name}/macs"] = fmt_k(m)
    v["ex/mixing/params"] = fmt_int(sum(p for n, p, _ in blocks if n in ("encoder2", "encoder3", "encoder4")))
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

    # Cost ratios over all datasets (costs do not need finished runs).
    names = {ds.id: ds.name for ds in DATASETS}
    for key in ("params", "macs"):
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
             "% nh = NanoHAR, ex = running example (3 s at 50 Hz, C = 9, K = 12)."]
    lines += [f"\\nvdef{{{k}}}{{{tex(val)}}}" for k, val in v.items()]
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--latency", type=Path, default=Path("data/mcu_latency_3s.csv"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--baseline", default="liteway-light")
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    rows, comparisons = collect(args.runs_dir, seeds, args.latency, args.baseline, args.n_boot)
    with (args.paper_dir / "figures" / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.paper_dir / "figures" / "results.pdf")
    table(rows, comparisons, args.baseline, args.paper_dir / "tables" / "results.tex")
    variables(rows, comparisons, args.baseline, args.paper_dir / "variables.tex")
    print(f"{len(comparisons)} of {len(DATASETS)} datasets finished for every model: {', '.join(comparisons)}")


if __name__ == "__main__":
    main()
