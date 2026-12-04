"""Appendix figure: estimated latency and peak RAM of MicroHAR, LITEWAY-Light, and CNN-HAR over the input shape.

Top row: channels from 3 to 60 at a 150-step window. Bottom row: window length from 60 to 750 steps at 6 channels.
Latency (12 classes) from the kernel cost model (micro_har.latency, eq. latency in the paper). Peak RAM is the
measured tensor arena of the full TFLM deployments (mcu/tflm_results/main/peak_tensors.csv), fitted per model as
a + b T C + c C + d T, which reproduces the measured arenas within a few percent (printed). Where a model's
measurements do not cover the shape (CNN-HAR was deployable only up to 12 channels and 300 steps), the line is
dashed. The dotted line is the board's arena. Ticks at the bottom of each panel mark the paper's 16 datasets.
Writes figures/scaling.pdf and variables-scaling.tex in the paper.

    uv run --group plots python scripts/paper_scaling.py --paper-dir ../NanoHAR
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from micro_har import latency  # noqa: E402
from micro_har.benchmark import DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_models import MAIN  # noqa: E402
from paper_results import arena_capacity_kb  # noqa: E402

PEAKS = ROOT / "mcu" / "tflm_results" / "main" / "peak_tensors.csv"
K = 12
T_FIXED, C_FIXED = 150, 6
CHANNELS = list(range(3, 61))
STEPS = list(range(60, 751, 6))
# Colors as in paper_results.py. Only the models the kernel cost model covers (no GRU, attention, or MLP-mixer
# operators), so that both panels show the same models.
MODELS = {
    MAIN: ("MicroHAR", "#e08a3c", lambda T, C, K: latency.micro_har_ms(T, C, K, full_mix=True)),
    "liteway-light": ("LITEWAY-Light", "#6f93c7", latency.liteway_ms),
    "cnn-har": ("CNN-HAR", "#c4b3e0", latency.cnn_har_ms),
}


def features(T, C):
    T, C = np.asarray(T, float), np.asarray(C, float)
    return np.stack([np.ones_like(T), T * C, C, T], axis=-1)


def fit_arena() -> dict:
    """Per model: least-squares coefficients of the arena in KB over (1, T C, C, T), and the measured shape range."""
    shape = {d.id: (d.T, d.C) for d in DATASETS}
    rows = [r for r in csv.DictReader(PEAKS.open()) if r["dataset"] in shape and r["arena_bytes"]]
    fits = {}
    for model in MODELS:
        rs = [r for r in rows if r["model"] == model]
        T, C = zip(*(shape[r["dataset"]] for r in rs))
        y = np.array([int(r["arena_bytes"]) / 1024 for r in rs])
        coef, *_ = np.linalg.lstsq(features(T, C), y, rcond=None)
        err = np.abs(features(T, C) @ coef - y) / y
        print(f"{model}: arena fit on {len(rs)} datasets, max error {100 * err.max():.1f} %")
        fits[model] = (coef, max(T), max(C))
    return fits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    args = ap.parse_args()
    fits = fit_arena()
    cap = arena_capacity_kb()
    sns.set_theme(style="ticks", context="paper", font_scale=0.62)
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.9))
    rows = [("Channels $C$", CHANNELS, lambda x: (T_FIXED, x), [d.C for d in DATASETS], f"$T = {T_FIXED}$"),
            ("Window $T$ (steps)", STEPS, lambda x: (x, C_FIXED), [d.T for d in DATASETS], f"$C = {C_FIXED}$")]
    ratios = []
    for r, (xlabel, xs, shape, marks, note) in enumerate(rows):
        xs = np.array(xs, float)
        for model, (label, color, ms) in MODELS.items():
            width, z = (1.6, 3) if model == MAIN else (1.0, 2)
            lat = np.array([ms(*shape(int(x)), K) for x in xs])
            axes[r, 0].plot(xs, lat, color=color, linewidth=width, label=label, zorder=z)
            coef, t_max, c_max = fits[model]
            ram = np.array([features(*shape(x)) @ coef for x in xs])
            inside = np.array([shape(x)[0] <= t_max and shape(x)[1] <= c_max for x in xs])
            axes[r, 1].plot(np.where(inside, xs, np.nan), ram, color=color, linewidth=width, zorder=z)
            if not inside.all():
                start = max(int(np.argmin(inside)) - 1, 0)
                axes[r, 1].plot(xs[start:], ram[start:], color=color, linewidth=width, linestyle=(0, (3, 2)), zorder=z)
            if model == "liteway-light":
                ratios += list(lat / np.array([latency.micro_har_ms(*shape(int(x)), K, full_mix=True) for x in xs]))
        axes[r, 1].axhline(cap, color="#b2182b", linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=1)
        for c, label in enumerate(("Latency (ms)", "Peak RAM (KB)")):
            ax = axes[r, c]
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel(f"{xlabel}, {note}", fontsize=5.5, labelpad=1.5)
            ax.set_ylabel(label, fontsize=5.5, labelpad=1.5)
            for m in sorted(set(marks)):
                ax.axvline(m, ymin=0, ymax=0.04, color="black", linewidth=0.5)
            ax.grid(True, which="major", linewidth=0.3, alpha=0.5)
            sns.despine(ax=ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=5.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8, w_pad=0.8)
    out = args.paper_dir / "figures" / "scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")
    ram = {m: [features(*shape(x)) @ fits[m][0] for _, xs, shape, _, _ in rows for x in xs] for m in MODELS}
    ram_ratio = np.array(ram["liteway-light"]) / np.array(ram[MAIN])
    v = {"scaling/lw/ms/min": f"{min(ratios):.1f}", "scaling/lw/ms/max": f"{max(ratios):.1f}",
         "scaling/lw/ram/min": f"{ram_ratio.min():.1f}", "scaling/lw/ram/max": f"{ram_ratio.max():.1f}",
         "scaling/full/ram/max": f"{max(ram[MAIN]):.0f}", "scaling/ram/cap": f"{cap:.0f}"}
    lines = ["% Generated by micro-har/scripts/paper_scaling.py. Do not edit by hand."]
    lines += [f"\\nvdef{{{k}}}{{{val}}}" for k, val in sorted(v.items())]
    (args.paper_dir / "variables-scaling.tex").write_text("\n".join(lines) + "\n")
    print(v)


if __name__ == "__main__":
    main()
