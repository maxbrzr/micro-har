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

from nano_har.benchmark import DATASETS  # noqa: E402
from nano_har.evaluate import load_run  # noqa: E402
from nano_har.metrics import per_class_f1  # noqa: E402
from nano_har.train import run_name  # noqa: E402

MODELS = ("liteway-light", "micro-har")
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
    sns.set_theme(style="ticks", context="paper", font_scale=0.7)
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    data = [{**r, "group": plot_group(r)} for r in rows if r["group"]]
    ax.axvline(0, color="0.6", linewidth=0.5, zorder=0)
    sns.stripplot(x=[r["delta"] for r in data], y=[r["group"] for r in data], order=list(PLOT_GROUPS), ax=ax, size=2.6,
                  color="#e08a3c", alpha=0.55, jitter=0.22, linewidth=0, zorder=2)
    labels = []
    for i, g in enumerate(PLOT_GROUPS):
        d = [r["delta"] for r in data if r["group"] == g]
        m = float(np.mean(d))
        ax.plot([m, m], [i - 0.32, i + 0.32], color="black", linewidth=1.2, zorder=3)
        labels.append(f"{g}\nmean ${m:+.1f}$, {len(d)} classes")
    ax.set_yticks(range(len(PLOT_GROUPS)), labels)
    ax.set_xlabel(r"Per-class F1, MicroHAR minus LITEWAY-Light (points) $\rightarrow$", fontsize=5.5, labelpad=1)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=5.4, length=0, pad=2)
    ax.tick_params(axis="x", labelsize=5, length=1.5, pad=1)
    sns.despine(ax=ax, left=True)
    fig.subplots_adjust(left=0.33, right=0.98, top=0.97, bottom=0.17)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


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
        if len(names) != len(f1["micro-har"]):
            raise SystemExit(f"{ds.id}: {len(names)} class names but {len(f1['micro-har'])} classes in the runs")
        for i, name in enumerate(names):
            g = group_of(ds.id, name)
            rows.append({"dataset": ds.id, "class": name, "group": g or "",
                         "lw": f1["liteway-light"][i], "mh": f1["micro-har"][i],
                         "delta": f1["micro-har"][i] - f1["liteway-light"][i]})
            if g is None:
                left_out.append(f"{ds.id}: {name}")

    with (args.paper_dir / "figures" / "activity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, args.paper_dir / "figures" / "activity.pdf")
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
    # Brief events split into postural transitions and falls (Sec. 6.4).
    for tag, is_fall in (("transition", False), ("fall", True)):
        d = [r["delta"] for r in rows if r["group"] == GROUPS[2] and (norm(r["class"]) in FALLS) == is_fall]
        v[f"act/{tag}/n"] = str(len(d))
        v[f"act/{tag}/mean"] = f"${np.mean(d):+.1f}$"
        v[f"act/{tag}/better"] = str(sum(x > 0 for x in d))
    # LITEWAY-Light's own mean per-class F1 in each row of the figure, to show where the classes are hard.
    for g, tag in zip(PLOT_GROUPS, ("static", "periodic", "transition", "fall")):
        v[f"act/{tag}/lw"] = f"{np.mean([float(r['lw']) for r in rows if r['group'] and plot_group(r) == g]):.0f}"
    v["act/leftout/n"] = str(sum(1 for r in rows if not r["group"]))
    (args.paper_dir / "variables-activity.tex").write_text(
        "% Generated by nano-har/scripts/paper_activity.py. Do not edit.\n"
        + "".join(f"\\nvdef{{{k}}}{{{val}}}\n" for k, val in v.items()))
    print(f"left out ({len(left_out)}): " + "; ".join(left_out))


if __name__ == "__main__":
    main()
