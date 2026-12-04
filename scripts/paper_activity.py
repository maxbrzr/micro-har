"""Per-class F1 of MicroHAR minus LITEWAY-Light, grouped by activity type (paper Sec. 6.2, Fig. activity).

    uv run --group plots python scripts/paper_activity.py --paper-dir ../NanoHAR \
        --datasets-dir "/Volumes/Samsung SSD/nano-har/datasets"

Class names come from the whar-datasets metadata (cached in --datasets-dir), per-class F1 from the pooled confusion
matrices of the runs (summed over folds, per seed, then averaged over seeds). Every class is assigned by name to one of
three groups. Classes that fit none of them (gestures, household tasks, elevator rides, stretching holds) are left out
and listed. Writes figures/activity.pdf, figures/activity.csv, and variables-activity.tex (one row per class, with its group), so the grouping
can be checked.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import pandas as pd  # noqa: E402

from micro_har.benchmark import DATASETS  # noqa: E402
from micro_har.evaluate import load_run  # noqa: E402
from micro_har.metrics import per_class_f1  # noqa: E402
from micro_har.train import run_name  # noqa: E402

from paper_models import FAST, MAIN  # noqa: E402  MicroHAR-Fast (csv/keys "mh") and MicroHAR (csv/keys "full")

FULL = MAIN
MODELS = ("liteway-light", FAST, FULL)
GROUPS = ("Static postures", "Periodic activities", "Transitions and brief events")


def norm(name: str) -> str:
    """Compact form for matching: whar-datasets splits camel case ("StandingUpFS" -> "Standing Up Fs") and changes
    separators, so compare lowercase letters and digits only."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


# Names as in the whar-datasets configs, normalized with norm(). Anything not listed is left out.
STATIC = {
    "sitting", "standing", "sit", "stand", "laying", "lying", "sleeping", "standing still", "sitting and relaxing",
    "lying down", "lying on back", "lying on right side", "standing in an elevator still",
}
BRIEF = {
    # postural transitions
    "stand to sit", "sit to stand", "sit to lie", "lie to sit", "stand to lie", "lie to stand", "transition",
    "standingupfs", "standingupfl", "lyingdownfs", "sittingdown", "sitting gettinguponachair", "lyingdown onabed",
    "picking up an object",
}
FALLS = {
    # falls and fall-like events (part of BRIEF, reported separately in the text)
    "fallingforw", "fallingright", "fallingback", "fallingleft", "fallingwithps", "fallingbacksc", "hittingobstacle",
    "syncope", "forwardfall", "backwardfall", "lateralfall", "falling forward using hands",
    "falling forward using knees", "falling backwards", "falling sideward", "falling sitting in empty chair",
}
BRIEF = BRIEF | FALLS
PERIODIC = {
    "walking", "walk", "jogging", "jog", "running", "upstairs", "downstairs", "walking upstairs", "walking downstairs",
    "walking forward", "walking left", "walking right", "running forward", "jumping", "jumping up", "jump front and back",
    "goingups", "goingdowns", "goupstairs", "godownstairs", "stairsup", "stairsdown", "climbing stairs",
    "ascending stairs", "descending stairs", "hopping", "bike", "biking", "cycling", "nordic walking", "rope jumping",
    "rowing", "walking in a parking lot", "walking on treadmill flat 4 km h", "walking on treadmill 15 incline 4 km h",
    "running on treadmill 8 km h", "exercising on a stepper", "exercising on a cross trainer",
    "cycling on exercise bike horizontal", "cycling on exercise bike vertical",
    "waist bends forward", "frontal elevation of arms", "knees bending crouching",
    # WEAR workouts: repeated movements
    "bench dips", "burpees", "jogging butt kicks", "jogging rotating arms", "jogging sidesteps", "jogging skipping",
    "lunges", "lunges complex", "push ups", "push ups complex", "sit ups", "sit ups complex",
}


STATIC, BRIEF, FALLS, PERIODIC = ({norm(x) for x in group} for group in (STATIC, BRIEF, FALLS, PERIODIC))


def group_of(dataset: str, name: str) -> str | None:
    n = norm(name)
    if dataset == "utd_mhad" and n not in {norm(x) for x in ("sit to stand", "stand to sit", "jog", "walk")}:
        return None  # single gestures and sports moves, neither postures nor periodic activities
    if n in STATIC:
        return GROUPS[0]
    if n in PERIODIC:
        return GROUPS[1]
    if n in BRIEF:
        return GROUPS[2]
    return None


def _fixed_order() -> dict[str, list[str]]:
    """Datasets whose config assigns activity ids in a fixed order, independent of the raw data, for when their
    metadata was cached on another machine. MotionSense and w-HAR number classes by first appearance and are left out
    without their cache."""
    from whar_datasets.config import cfg_hhar, cfg_uci_har, cfg_up_fall
    return {"uci_har": list(cfg_uci_har.ALL_ACTIVITIES), "hhar": list(cfg_hhar.HHAR_ACTIVITY_NAMES),
            "up_fall": list(cfg_up_fall.UP_FALL_ACTIVITY_NAMES)}


FIXED_ORDER = _fixed_order()


def class_names(dataset: str, datasets_dir: Path) -> list[str] | None:
    """Class names in activity_id order, from the metadata that whar-datasets cached when the runs were prepared.
    Read directly rather than through the preprocessing pipeline, which would re-extract archives."""
    path = datasets_dir / dataset / "window_3" / dataset / "metadata" / "activity_df.parquet"
    if not path.exists():
        return FIXED_ORDER.get(dataset)
    df = pd.read_parquet(path).drop_duplicates("activity_id").sort_values("activity_id")
    return [str(x) for x in df["activity_name"]]


def class_f1(runs_dir: Path, model: str, dataset: str, seeds: list[int]) -> np.ndarray | None:
    scores = []
    for seed in seeds:
        path = runs_dir / run_name(model, dataset, seed, 3.0) / "result.json"
        if not path.exists():
            return None
        run = load_run(path)
        scores.append(per_class_f1(sum(run.cms.values())))
    return 100 * np.mean(scores, axis=0)


PLOT_GROUPS = ("Static postures", "Periodic activities", "Postural transitions", "Falls")


def plot_group(r: dict) -> str:
    """Row of the figure: the brief group is split into postural transitions and falls (Sec. 6.4)."""
    if r["group"] != GROUPS[2]:
        return r["group"]
    return "Falls" if norm(r["class"]) in FALLS else "Postural transitions"


def plot(rows: list[dict], out: Path) -> None:
    """Per-class F1 minus LITEWAY-Light, one row per group: MicroHAR (light orange, upper) and MicroHAR-Full (dark,
    lower), each with its group mean as a bar."""
    sns.set_theme(style="ticks", context="paper", font_scale=0.7)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    data = [{**r, "group": plot_group(r)} for r in rows if r["group"]]
    ax.axvline(0, color="0.6", linewidth=0.5, zorder=0)
    rng = np.random.default_rng(0)
    variants = (("delta", "MicroHAR-Fast", "#e08a3c", -0.19), ("delta_full", "MicroHAR", "#a3501b", 0.19))
    labels = []
    for i, g in enumerate(PLOT_GROUPS):
        means = []
        for key, name, color, off in variants:
            d = np.array([float(r[key]) for r in data if r["group"] == g])
            ax.scatter(d, i + off + rng.uniform(-0.1, 0.1, len(d)), s=2.6, color=color, alpha=0.6, linewidths=0,
                       zorder=2, label=name if i == 0 else None)
            m = float(d.mean())
            ax.plot([m, m], [i + off - 0.16, i + off + 0.16], color=color, linewidth=1.3, zorder=3)
            ax.plot([m, m], [i + off - 0.16, i + off + 0.16], color="black", linewidth=0.4, zorder=4)
            means.append(m)
        n = sum(1 for r in data if r["group"] == g)
        labels.append(f"{g}, {n} classes\nmeans ${means[0]:+.1f}$ and ${means[1]:+.1f}$")
    ax.set_yticks(range(len(PLOT_GROUPS)), labels)
    ax.set_ylim(len(PLOT_GROUPS) - 0.5, -0.5)
    ax.set_xlabel(r"Per-class F1 minus LITEWAY-Light (points) $\rightarrow$", fontsize=5.5, labelpad=1)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=5.2, length=0, pad=2)
    ax.tick_params(axis="x", labelsize=5, length=1.5, pad=1)
    ax.legend(loc="lower right", fontsize=5, frameon=False, markerscale=2.5, handletextpad=0.2, borderaxespad=0.2)
    sns.despine(ax=ax, left=True)
    fig.subplots_adjust(left=0.36, right=0.98, top=0.98, bottom=0.15)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_models(rows: list[dict], runs_dir: Path, seeds: list[int], out: Path) -> dict[str, dict[str, float]]:
    """Mean per-class F1 of every model in each row group (the paper figure): one panel per group with its own axis
    range, one dot per model, in the colors and order of the results figure. Classes are those of the csv, located by
    their stored index. Returns {model: {plot group: mean F1}} and writes figures/activity_models.csv."""
    from paper_results import FIGURE_MODELS, PALETTE, SHOWN
    data = [{**r, "group": plot_group(r)} for r in rows if r["group"]]
    means, sds = {}, {}
    for m in FIGURE_MODELS:
        # Per seed, the group mean over the same classes; the dot is their mean, the whisker their SD (training noise,
        # the yardstick for comparing models on the same classes, unlike the spread over classes).
        per_seed = []
        for seed in seeds:
            f1 = {ds: class_f1(runs_dir, m, ds, [seed]) for ds in {r["dataset"] for r in data}}
            if any(v is None for v in f1.values()):
                raise SystemExit(f"{m}: runs not finished on every dataset")
            per_seed.append({g: float(np.mean([f1[r["dataset"]][int(r["index"])] for r in data if r["group"] == g]))
                             for g in PLOT_GROUPS})
        means[m] = {g: float(np.mean([x[g] for x in per_seed])) for g in PLOT_GROUPS}
        sds[m] = {g: float(np.std([x[g] for x in per_seed], ddof=1)) for g in PLOT_GROUPS}
    with out.with_name("activity_models.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", *PLOT_GROUPS, *(f"{g} SD" for g in PLOT_GROUPS)])
        w.writerows([m, *(f"{means[m][g]:.2f}" for g in PLOT_GROUPS), *(f"{sds[m][g]:.2f}" for g in PLOT_GROUPS)]
                    for m in FIGURE_MODELS)

    sns.set_theme(style="ticks", context="paper", font_scale=0.7)
    fig, axes = plt.subplots(1, len(PLOT_GROUPS), figsize=(3.4, 1.9), sharey=True)
    colors = dict(zip(FIGURE_MODELS, PALETTE))
    models = SHOWN  # MicroHAR first, as in the results figure, MicroHAR-Fast only in the ablations
    for ax, g in zip(axes, PLOT_GROUPS):
        n = sum(1 for r in data if r["group"] == g)
        for y, m in enumerate(models):
            ax.axhline(y, color="0.92", linewidth=0.4, zorder=0)
            ax.errorbar(means[m][g], y, xerr=sds[m][g], fmt="none", ecolor="0.35", elinewidth=0.5, capsize=1.2,
                        capthick=0.5, zorder=2)
            ax.scatter(means[m][g], y, s=11, color=colors[m], zorder=3,
                       edgecolors="black", linewidths=0.3)
        lo = min(means[m][g] - sds[m][g] for m in models)
        hi = max(means[m][g] + sds[m][g] for m in models)
        pad = 0.12 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(f"{g}\n{n} classes", fontsize=5.2, pad=2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        ax.tick_params(axis="x", labelsize=4.8, length=1.5, pad=1)
        ax.tick_params(axis="y", length=0, labelsize=5.2, pad=2)
        sns.despine(ax=ax, left=True)
    axes[0].set_yticks(range(len(models)), [FIGURE_MODELS[m] for m in models])
    axes[0].set_ylim(len(models) - 0.5, -0.5)
    fig.supxlabel(r"Mean per-class F1 (%) $\rightarrow$", fontsize=5.5, y=0.035)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.86, bottom=0.17, wspace=0.18)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return means


def add_full(rows: list[dict], runs_dir: Path, seeds: list[int]) -> None:
    """Add MicroHAR-Full's per-class F1 to csv rows without it. A row's class index is its stored "index", or else
    found by matching its MicroHAR F1 to the runs (unique to 1e-6 on every class, checked 2026-11-28), since the
    whar-datasets cache with the class names may be gone."""
    for ds in {r["dataset"] for r in rows}:
        mh = class_f1(runs_dir, FAST, ds, seeds)
        full = class_f1(runs_dir, FULL, ds, seeds)
        if full is None:
            raise SystemExit(f"{ds}: MicroHAR-Full runs not finished")
        for r in (r for r in rows if r["dataset"] == ds):
            if r.get("index") in (None, ""):
                hit = np.where(np.abs(mh - float(r["mh"])) < 1e-6)[0]
                if len(hit) != 1:
                    raise SystemExit(f"{ds} {r['class']}: class index not unique from MicroHAR's F1")
                r["index"] = int(hit[0])
            i = int(r["index"])
            r["full"], r["delta_full"] = full[i], full[i] - float(r["lw"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/Volumes/Samsung SSD/nano-har/datasets"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--from-csv", action="store_true",
                    help="keep the rows of the existing figures/activity.csv and compute only the datasets missing from it, "
                         "e.g. once some datasets are deleted from the SSD")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    rows, left_out, skipped = [], [], []
    if args.from_csv:
        with (args.paper_dir / "figures" / "activity.csv").open() as f:
            rows = [{**r, "delta": float(r["delta"])} for r in csv.DictReader(f)]
        present = {r["dataset"] for r in rows}
    else:
        present = set()
    # With --from-csv, keep the rows in the csv and add only the datasets missing from it.
    for ds in [ds for ds in DATASETS if ds.id not in present]:
        f1 = {m: class_f1(args.runs_dir, m, ds.id, seeds) for m in MODELS}
        if any(v is None for v in f1.values()):
            print(f"{ds.id}: runs not finished, skipped")
            skipped.append(ds.name)
            continue
        names = class_names(ds.id, args.datasets_dir)
        if names is None:
            print(f"{ds.id}: no cached class names in {args.datasets_dir}, skipped")
            skipped.append(ds.name)
            continue
        if len(names) != len(f1[FAST]):
            raise SystemExit(f"{ds.id}: {len(names)} class names but {len(f1[FAST])} classes in the runs")
        for i, name in enumerate(names):
            g = group_of(ds.id, name)
            rows.append({"dataset": ds.id, "index": i, "class": name, "group": g or "",
                         "lw": f1["liteway-light"][i], "mh": f1[FAST][i],
                         "delta": f1[FAST][i] - f1["liteway-light"][i],
                         "full": f1[FULL][i], "delta_full": f1[FULL][i] - f1["liteway-light"][i]})
            if g is None:
                left_out.append(f"{ds.id}: {name}")

    add_full(rows, args.runs_dir, seeds)
    fields = ["dataset", "index", "class", "group", "lw", "mh", "delta", "full", "delta_full"]
    with (args.paper_dir / "figures" / "activity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    model_means = plot_models(rows, args.runs_dir, seeds, args.paper_dir / "figures" / "activity.pdf")
    # Numbers for the text (Sec. 6.2), keys act/<group>/..., used as \\nv{act/...}.
    v = {"act/datasets/n": str(len({r["dataset"] for r in rows})),
         "act/skipped": ", ".join(skipped) if skipped else "none"}
    for g, tag in zip(GROUPS, ("static", "periodic", "brief")):
        d = [r["delta"] for r in rows if r["group"] == g]
        print(f"{g}: {len(d)} classes, mean {np.mean(d):+.2f}, median {np.median(d):+.2f}")
        v[f"act/{tag}/n"] = str(len(d))
        v[f"act/{tag}/mean"] = f"${np.mean(d):+.1f}$"
        v[f"act/{tag}/median"] = f"${np.median(d):+.1f}$"
        v[f"act/{tag}/better"] = str(sum(x > 0 for x in d))
        f = [float(r["delta_full"]) for r in rows if r["group"] == g]
        v[f"act/full/{tag}/mean"] = f"${np.mean(f):+.1f}$"
        v[f"act/full/{tag}/better"] = str(sum(x > 0 for x in f))
    # Brief events split into postural transitions and falls (Sec. 6.4).
    for tag, is_fall in (("transition", False), ("fall", True)):
        d = [r["delta"] for r in rows if r["group"] == GROUPS[2] and (norm(r["class"]) in FALLS) == is_fall]
        v[f"act/{tag}/n"] = str(len(d))
        v[f"act/{tag}/mean"] = f"${np.mean(d):+.1f}$"
        v[f"act/{tag}/better"] = str(sum(x > 0 for x in d))
        f = [float(r["delta_full"]) for r in rows if r["group"] == GROUPS[2] and (norm(r["class"]) in FALLS) == is_fall]
        v[f"act/full/{tag}/mean"] = f"${np.mean(f):+.1f}$"
    # LITEWAY-Light's own mean per-class F1 in each row of the figure, to show where the classes are hard.
    for g, tag in zip(PLOT_GROUPS, ("static", "periodic", "transition", "fall")):
        v[f"act/{tag}/lw"] = f"{np.mean([float(r['lw']) for r in rows if r['group'] and plot_group(r) == g]):.0f}"
    v["act/leftout/n"] = str(sum(1 for r in rows if not r["group"]))
    # Every model's mean per-class F1 per row of the figure (act/model/<model>/<group>), and the best model per group.
    tags = dict(zip(PLOT_GROUPS, ("static", "periodic", "transition", "fall")))
    from paper_results import FIGURE_MODELS
    for m, by_group in model_means.items():
        key = "full" if m == FULL else m
        for g, x in by_group.items():
            v[f"act/model/{key}/{tags[g]}"] = f"{x:.1f}"
    for g, tag in tags.items():
        best = max(model_means, key=lambda m: model_means[m][g])
        v[f"act/best/{tag}"] = FIGURE_MODELS[best]
    (args.paper_dir / "variables-activity.tex").write_text(
        "% Generated by micro-har/scripts/paper_activity.py. Do not edit.\n"
        + "".join(f"\\nvdef{{{k}}}{{{val}}}\n" for k, val in v.items()))
    print(f"left out ({len(left_out)}): " + "; ".join(left_out))


if __name__ == "__main__":
    main()
