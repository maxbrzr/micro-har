"""Write the MCU operator-cost numbers and the kernel table of the paper (Section 3) from the measurements in mcu/results.

    uv run --group plots python mcu/paper_mcu.py --paper-dir ../NanoHAR

Writes `variables-mcu.tex` (keys `mcu/...`, used as \\nv{mcu/...}), `tables/kernels.tex`, `tables/deployment.tex`, and
`figures/liteway.pdf` and `figures/kernels.pdf` (need the plots group). Every number comes from
mcu/results/*.csv (on-device cycles, nRF5340 application core at 128 MHz) and the fitted coefficients in
src/micro_har/latency.py (refit with mcu/fit_latency.py --write).
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gen_ops  # noqa: E402
from fit_latency import measured  # noqa: E402

from micro_har import latency  # noqa: E402

RESULTS = Path(__file__).parent / "results"
MHZ = latency.CLOCK_MHZ
DATASETS = {"wisdm": "WISDM", "uci_har": "UCI-HAR", "hugadb": "HuGaDB", "pamap2": "PAMAP2"}

# Kernel family -> (row label, what runs on the M33 in the toolchain we use).
KERNELS = [
    ("CONV", "Convolution, $k > 1$", "\\texttt{arm\\_convolve\\_s8}"),
    ("CONV 1x1", "Convolution $1{\\times}1$, stride 1", "\\texttt{arm\\_convolve\\_1x1\\_s8\\_fast}"),
    ("CONV 1x1 strided", "Convolution $1{\\times}1$, stride 2", "\\texttt{arm\\_convolve\\_1x1\\_s8}"),
    ("DW mult1", "Depthwise, multiplier 1", "\\texttt{arm\\_depthwise\\_conv\\_s8\\_opt}"),
    ("DW mult4k time", "Depthwise, multiplier $4n$, $k{\\times}1$", "\\texttt{arm\\_depthwise\\_conv\\_s8}"),
    ("DW mult4k", "Depthwise, multiplier $4n$, other", "\\texttt{arm\\_depthwise\\_conv\\_s8}"),
    ("DW multX", "Depthwise, other multiplier", "\\texttt{arm\\_depthwise\\_conv\\_s8}"),
    ("FC", "Fully connected", "\\texttt{arm\\_fully\\_connected\\_s8}"),
    ("ADD", "Elementwise add", "\\texttt{arm\\_elementwise\\_add\\_s8}"),
    ("MUL", "Elementwise multiply", "\\texttt{arm\\_elementwise\\_mul\\_s8}"),
    ("MAXPOOL", "Max pooling", "\\texttt{arm\\_max\\_pool\\_s8}"),
    ("AVGPOOL", "Average pooling", "\\texttt{arm\\_avgpool\\_s8}"),
    ("SOFTMAX", "Softmax", "\\texttt{arm\\_softmax\\_s8}"),
    ("REDUCEMAX", "Reduce max", "reference"),
    ("TRANSPOSE", "Transpose", "reference"),
    ("LEAKYRELU", "LeakyReLU", "reference"),
    ("LUT", "ELU, GELU (lookup table)", "reference"),
]


def fmt(x: float, digits: int = 1) -> str:
    return f"{x:,.{digits}f}".replace(",", "{,}")


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def rows_of(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


# Held-out models: (model in the CSV, operator list from the latency model, label for the per-model keys).
HELD_OUT = [
    ("microhar", lambda ds: latency.micro_har_ops(ds.T, ds.C, ds.K), "mh"),
    ("microhar_full", lambda ds: latency.micro_har_ops(ds.T, ds.C, ds.K, full_mix=True), "full"),
    ("lwlight_fold", lambda ds: latency.liteway_ops(ds.T, ds.C, ds.K, fold=True), "lwfold"),
    ("lwlight", lambda ds: latency.liteway_ops(ds.T, ds.C, ds.K, fold=False), "lw"),
    ("cnnhar", lambda ds: latency.cnn_har_ops(ds.T, ds.C, ds.K), "cnn"),
]


def validation(v: dict[str, str]) -> list[dict]:
    """Held-out validation of the latency model on whole models the fit never saw: MicroHAR, LITEWAY-Light in the
    deployment layout and as released, and CNN-HAR, on every dataset where all their operators were measured
    (results/nrf5340_cmsisnn_micro.csv and _baselines.csv). Errors are prediction / measurement - 1."""
    from micro_har.benchmark import DATASETS as ALL
    cyc = {}
    for name in ("nrf5340_cmsisnn_micro.csv", "nrf5340_cmsisnn_baselines.csv", "nrf5340_cmsisnn_full.csv"):
        if not (RESULTS / name).exists():
            continue  # nrf5340_cmsisnn_full.csv: MicroHAR with full mixing, `gen_ops.py --set full` (findings 14.15)
        cyc.update({(r["model"], r["dataset"], r["name"]): int(r["median_cycles"]) for r in rows_of(RESULTS / name)})
    totals, op_err, n_ops = {}, [], 0
    points: list[dict] = []  # predicted against measured latency of whole models, for the kernel figure
    for model, ops_of, tag in HELD_OUT:
        errs, measured_ms = [], {}
        for ds in ALL:
            ops = ops_of(ds)
            if not all((model, ds.id, o.name) in cyc for o in ops):
                continue
            meas = [cyc[(model, ds.id, o.name)] for o in ops]
            errs.append(sum(latency.cycles(o) for o in ops) / sum(meas) - 1)
            measured_ms[ds.id] = sum(meas) / MHZ / 1e3
            if tag == "mh":  # the separable variant (ablations only): kept for its own keys, not in the statistics
                continue
            n_ops += len(ops)
            op_err += [abs(latency.cycles(o) / m - 1) for o, m in zip(ops, meas)]
            points.append({"model": tag, "dataset": ds.id, "measured": measured_ms[ds.id],
                           "predicted": sum(latency.cycles(o) for o in ops) / MHZ / 1e3,
                           "macs": sum(o.macs for o in ops)})
        if not errs:
            print(f"validation: no measured operators for {model}, left out")
            continue
        totals[tag] = (errs, measured_ms)
        v[f"mcu/val/{tag}/n"] = str(len(errs))
        v[f"mcu/val/{tag}/err/lo"] = f"{100 * min(errs):+.1f}".replace("-", "$-$")
        v[f"mcu/val/{tag}/err/hi"] = f"{100 * max(errs):+.1f}".replace("-", "$-$")
        v[f"mcu/val/{tag}/abserr/max"] = f"{100 * max(abs(e) for e in errs):.1f}"
        v[f"mcu/val/{tag}/abserr/min"] = f"{100 * min(abs(e) for e in errs):.1f}"
    all_errs = [abs(e) for tag, (errs, _) in totals.items() if tag != "mh" for e in errs]
    v["mcu/heldout/n"] = fmt(n_ops, 0)
    v["mcu/val/models/n"] = str(len(all_errs))
    v["mcu/val/total/maxerr"] = pct(max(all_errs))
    v["mcu/val/total/mederr"] = f"{100 * statistics.median(all_errs):.1f}"
    v["mcu/val/op/mederr"] = f"{100 * statistics.median(op_err):.1f}"
    # Measured against measured: MicroHAR and CNN-HAR relative to LITEWAY-Light in the deployment layout.
    lw = totals["lwfold"][1]
    names = {d.id: d.name for d in ALL}
    for tag in ("mh", "cnn"):
        r = {d: totals[tag][1][d] / lw[d] for d in totals[tag][1] if d in lw}
        lo, hi = min(r, key=r.get), max(r, key=r.get)
        v[f"mcu/meas/{tag}/lw/n"] = str(len(r))
        v[f"mcu/meas/{tag}/lw/min"], v[f"mcu/meas/{tag}/lw/max"] = fmt(r[lo], 2), fmt(r[hi], 2)
        v[f"mcu/meas/{tag}/lw/min/dataset"], v[f"mcu/meas/{tag}/lw/max/dataset"] = names[lo], names[hi]
        v[f"mcu/meas/{tag}/lw/median"] = fmt(statistics.median(r.values()), 2)
    return points


TFLM = Path(__file__).parent / "tflm_results"


def listing(items: list[str]) -> str:
    """"A", "A and B", "A, B, and C" (serial comma)."""
    return " and ".join(items) if len(items) < 3 else ", ".join(items[:-1]) + ", and " + items[-1]


def tflm(v: dict[str, str]) -> None:
    """Full TFLite Micro deployments (mcu/tflm/run.py with HARena's pipeline: int8, -Os, 128 MHz), all datasets.

    Kernel-level latency for the overhead ratio: the operator lists measured in results/*_micro.csv (MicroHAR) and
    *_baselines.csv (LITEWAY-Light as released, `lwlight`), which are the operators the export contains.
    """
    import json

    from micro_har.benchmark import DATASETS as ALL
    exp = TFLM / "main" / "experiments"
    load = lambda m, d: json.loads((exp / m / f"{d}.json").read_text())  # noqa: E731
    cyc = {}
    for name in ("nrf5340_cmsisnn_micro.csv", "nrf5340_cmsisnn_baselines.csv", "nrf5340_cmsisnn_full.csv"):
        if not (RESULTS / name).exists():
            continue  # nrf5340_cmsisnn_full.csv: MicroHAR with full mixing, `gen_ops.py --set full` (findings 14.15)
        cyc.update({(r["model"], r["dataset"], r["name"]): int(r["median_cycles"]) for r in rows_of(RESULTS / name)})
    names = {d.id: d.name for d in ALL}
    ms, arena, flash, over = defaultdict(dict), defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for ds in ALL:
        for tag, model, kmodel, ops in (
                ("mh", "micro-har", "microhar", latency.micro_har_ops(ds.T, ds.C, ds.K)),
                ("lw", "liteway-light", "lwlight", latency.liteway_ops(ds.T, ds.C, ds.K, fold=False))):
            r = load(model, ds.id)
            if r["status"] != "runs_within_window":
                raise SystemExit(f"TFLM {model} {ds.id}: {r['status']}")
            ms[tag][ds.id] = r["mean_ms"]
            arena[tag][ds.id] = r["memory"]["tensor_arena_used_bytes"]
            flash[tag][ds.id] = r["flash_bytes"]
            if all((kmodel, ds.id, o.name) in cyc for o in ops):
                over[tag][ds.id] = r["mean_ms"] / (sum(cyc[(kmodel, ds.id, o.name)] for o in ops) / MHZ / 1e3)
    kb = lambda b: fmt(b / 1024, 1)  # noqa: E731
    v["mcu/tflm/n"] = str(len(ms["mh"]))
    ratio = {d: ms["mh"][d] / ms["lw"][d] for d in ms["mh"]}
    lo, hi = min(ratio, key=ratio.get), max(ratio, key=ratio.get)
    v["mcu/tflm/ratio/min"], v["mcu/tflm/ratio/max"] = fmt(ratio[lo], 2), fmt(ratio[hi], 2)
    v["mcu/tflm/ratio/min/dataset"], v["mcu/tflm/ratio/max/dataset"] = names[lo], names[hi]
    v["mcu/tflm/ratio/median"] = fmt(statistics.median(ratio.values()), 2)
    for tag in ("mh", "lw"):
        v[f"mcu/tflm/{tag}/ms/min"] = fmt(min(ms[tag].values()))
        v[f"mcu/tflm/{tag}/ms/max"] = fmt(max(ms[tag].values()), 0)
        v[f"mcu/tflm/{tag}/arena/min"], v[f"mcu/tflm/{tag}/arena/max"] = kb(min(arena[tag].values())), kb(max(arena[tag].values()))
        v[f"mcu/tflm/{tag}/flash/min"], v[f"mcu/tflm/{tag}/flash/max"] = kb(min(flash[tag].values())), kb(max(flash[tag].values()))
        v[f"mcu/tflm/{tag}/over/min"] = fmt(min(over[tag].values()))
        v[f"mcu/tflm/{tag}/over/max"] = fmt(max(over[tag].values()))
    # Operators in the deployed TFLite exports (mcu/tflm/compare_ops.py, HARena litert venv).
    check = RESULTS / "tflite_ops_check.json"
    if check.exists():
        rows = json.loads(check.read_text())
        for tag, model in (("full", "micro-har+full_mix=true,stem1_linear=false"), ("lw", "liteway-light"),
                           ("lwfold", "liteway-light-fold")):
            n = [r["n_ops"] for r in rows if r["model"] == model and "n_ops" in r]
            if n:
                v[f"mcu/tflite/{tag}/ops/min"], v[f"mcu/tflite/{tag}/ops/max"] = str(min(n)), str(max(n))
        for tag in ("mh", "lw"):  # the released LITEWAY-Light here (tag lw)
            for d in ("hapt", "uci_har", "uma_fall", "pamap2"):
                v[f"mcu/tflm/{tag}/{d}/ms"] = fmt(ms[tag][d])
                v[f"mcu/tflm/{tag}/{d}/arena"] = kb(arena[tag][d])
                v[f"mcu/tflm/{tag}/{d}/flash"] = kb(flash[tag][d])
    ar = {d: arena["mh"][d] / arena["lw"][d] for d in arena["mh"]}
    v["mcu/tflm/arena/ratio/min"], v["mcu/tflm/arena/ratio/max"] = fmt(min(ar.values()), 2), fmt(max(ar.values()), 2)
    v["mcu/tflm/flash/smaller/n"] = str(sum(flash["mh"][d] < flash["lw"][d] for d in flash["mh"]))
    v["mcu/tflm/flash/larger/names"] = listing([names[d] for d in flash["mh"] if flash["mh"][d] >= flash["lw"][d]])
    budget = 1500.0  # half of a 3 s window (50 % overlap), Sec. 5.4
    late = [names[d] for d in ms["lw"] if ms["lw"][d] > budget]
    v["mcu/tflm/lw/late"] = ", ".join(late) or "none"
    # LITEWAY-Light as compared in the paper: in the folded layout (fold.py, findings 18.1). The keys above stay on
    # the released export, which the kernel measurements and the HARENA comparison use.
    fold_ms = {d.id: load("liteway-light-fold", d.id)["mean_ms"] for d in ALL}
    v["mcu/tflm/lwfold/late"] = ", ".join(names[d] for d in fold_ms if fold_ms[d] > budget) or "none"
    for d in ("uci_har", "uma_fall"):
        v[f"mcu/tflm/lwfold/{d}/ms"] = fmt(fold_ms[d])
    v["mcu/tflm/mh/late/n"] = str(sum(x > budget for x in ms["mh"].values()))
    # The other neural baselines: on how many datasets they fit the board (RAM and flash) and meet the budget.
    # Folded where it lowers latency (LITEWAY, TinierHAR, TinyHAR), as in paper_results.py (findings 18.1).
    for tag, model in (("lwfull", "liteway-fold"), ("cnn", "cnn-har"), ("tinier", "tinierhar-fold"),
                       ("tiny", "tinyhar-fold"), ("mlp", "mlp-har")):
        res = {d.id: load(model, d.id) for d in ALL}
        ok = {d: r for d, r in res.items() if r["status"] in ("runs_within_window", "runs_slower_than_window")}
        v[f"mcu/tflm/{tag}/fit/n"] = str(len(ok))
        v[f"mcu/tflm/{tag}/nofit/n"] = str(sum(r["status"] == "memory_does_not_fit" for r in res.values()))
        late_b = [names[d] for d, r in ok.items() if r["mean_ms"] > budget]
        v[f"mcu/tflm/{tag}/late/n"] = str(len(late_b))
        v[f"mcu/tflm/{tag}/ms/min"] = fmt(min(r["mean_ms"] for r in ok.values()), 0)
        v[f"mcu/tflm/{tag}/ms/max"] = fmt(max(r["mean_ms"] for r in ok.values()), 0)
    # The random forest: plain C firmware, not TFLM, int8 like the networks (mcu/forest/run_all.sh, findings 11.13 to
    # 11.16). A paper dataset missing from the CSV did not fit the flash.
    import csv
    forest = {r["dataset"]: r for r in csv.DictReader((RESULTS / "nrf5340_forest.csv").open())}
    forest = {d: r for d, r in forest.items() if d in names}
    rf_ms = {d: int(r["median_cycles"]) / 128e3 for d, r in forest.items()}
    rf_ram = {d: int(r["ram_bytes"]) / 1024 for d, r in forest.items()}
    rf_model = {d: int(r["model_bytes"]) / 1024 for d, r in forest.items()}
    rf_flash = {d: int(r["firmware_flash_bytes"]) / 1024 for d, r in forest.items()}
    v["mcu/rf/fit/n"] = str(len(forest))
    v["mcu/rf/nofit"] = listing([names[d] for d in names if d not in forest])
    v["mcu/rf/ms/min"], v["mcu/rf/ms/max"] = fmt(min(rf_ms.values()), 2), fmt(max(rf_ms.values()), 1)
    v["mcu/rf/ms/max/dataset"] = names[max(rf_ms, key=rf_ms.get)]
    v["mcu/rf/ram/min"], v["mcu/rf/ram/max"] = fmt(min(rf_ram.values()), 1), fmt(max(rf_ram.values()), 1)
    v["mcu/rf/model/min"], v["mcu/rf/model/max"] = fmt(min(rf_model.values()), 0), fmt(max(rf_model.values()), 0)
    v["mcu/rf/model/max/dataset"] = names[max(rf_model, key=rf_model.get)]
    v["mcu/rf/flash/max"] = fmt(max(rf_flash.values()), 0)
    v["mcu/rf/faster/n"] = str(sum(rf_ms[d] < ms["mh"][d] for d in rf_ms if d in ms["mh"]))
    v["mcu/rf/flash/max/dataset"] = names[max(rf_flash, key=rf_flash.get)]
    v["mcu/tflm/lwfull/late"] = listing([names[d] for d in ms["mh"] if load("liteway-fold", d)["mean_ms"] > budget])
    v["mcu/tflm/lw/late/n"] = str(len(late))

    # Deployment layout against the direct export of the same trained MicroHAR, as full TFLM deployments.
    direct = {d: load("micro-har-direct", d)["mean_ms"] / ms["mh"][d] for d in ("wisdm", "hapt", "uci_har", "pamap2")}
    v["mcu/tflm/direct/n"] = str(len(direct))
    v["mcu/tflm/direct/min"], v["mcu/tflm/direct/max"] = fmt(min(direct.values()), 2), fmt(max(direct.values()), 2)
    # The same for MicroHAR itself (full mixing, ReLU stem), once its direct exports are deployed.
    full, full_direct = "micro-har+full_mix=true,stem1_linear=false", "micro-har-direct+full_mix=true,stem1_linear=false"
    pairs = [d for d in direct if (exp / full_direct / f"{d}.json").exists() and (exp / full / f"{d}.json").exists()]
    if len(pairs) == len(direct):
        fd = [load(full_direct, d)["mean_ms"] / load(full, d)["mean_ms"] for d in pairs]
        v["mcu/tflm/full/direct/min"], v["mcu/tflm/full/direct/max"] = fmt(min(fd), 2), fmt(max(fd), 2)
    # Build sensitivity on HAPT: -O3 instead of HARena's -Os.
    o3 = TFLM / "smoke_O3" / "experiments"
    for tag, model in (("mh", "micro-har"), ("lw", "liteway-light")):
        v[f"mcu/tflm/o3/{tag}/hapt/ms"] = fmt(json.loads((o3 / model / "hapt.json").read_text())["mean_ms"])


def memory(v: dict[str, str]) -> None:
    """Which tensors set the peak RAM of the full deployments (tflm_results/main/peak_tensors.csv, written by
    mcu/tflm/peak_tensors.py from the deployed model.tflite): planned activations at the peak against the measured
    arena. The rest of the arena is the interpreter's tensor and operator structures and kernel scratch buffers."""
    import numpy as np

    from micro_har.benchmark import DATASETS as ALL
    channels = {d.id: d.C for d in ALL}
    rows = [r for r in rows_of(TFLM / "main" / "peak_tensors.csv") if r["arena_bytes"] and r["dataset"] in channels]
    by = {(r["model"], r["dataset"]): r for r in rows}
    kb = lambda b: fmt(b / 1024, 1)  # noqa: E731
    for tag, model in (("mh", "micro-har"), ("lw", "liteway-light"), ("lwfull", "liteway"), ("tinier", "tinierhar"),
                       ("cnn", "cnn-har")):
        rs = [r for r in rows if r["model"] == model]
        over = [int(r["arena_bytes"]) - int(r["peak_bytes"]) for r in rs]
        share = [int(r["peak_bytes"]) / int(r["arena_bytes"]) for r in rs]
        v[f"mcu/mem/{tag}/over/min"], v[f"mcu/mem/{tag}/over/max"] = kb(min(over)), kb(max(over))
        v[f"mcu/mem/{tag}/share/min"], v[f"mcu/mem/{tag}/share/max"] = pct(min(share)), pct(max(share))
        v[f"mcu/mem/{tag}/ops/min"] = str(min(int(r["n_ops"]) for r in rs))
        v[f"mcu/mem/{tag}/ops/max"] = str(max(int(r["n_ops"]) for r in rs))
        slope, _ = np.polyfit([channels[r["dataset"]] for r in rs], over, 1)
        v[f"mcu/mem/{tag}/over/perchannel"] = fmt(slope, 0)
    # Where the peak lies. LITEWAY-Light: its LeakyReLU runs in float32 (the quantizer leaves it there), so input and
    # output of the activation after Stem 2 are live at 4 bytes per value, with the int8 Stem 1 output kept for the
    # shortcut. MicroHAR: the float32 input window and its int8 copy; inside the network, the explicit PAD that the
    # converter puts before a strided depthwise convolution, which copies its input.
    lw_at = {r["int8_op"] for r in rows if r["model"] == "liteway-light"}
    mh_at = {r["op"] for r in rows if r["model"] == "micro-har"} | {r["int8_op"] for r in rows if r["model"] == "micro-har"}
    if lw_at != {"LEAKY_RELU"} or mh_at != {"QUANTIZE", "PAD"}:
        raise SystemExit(f"peak operators changed: LITEWAY-Light {lw_at}, MicroHAR {mh_at}; reread Sec. 3.5")
    lw_share = [int(r["peak_bytes"]) / int(r["arena_bytes"]) for r in rows if r["model"] == "liteway-light"]
    v["mcu/mem/lw/share/median"] = pct(statistics.median(lw_share))
    for ds in ("uci_har", "pamap2"):
        mh, lw = by[("micro-har", ds)], by[("liteway-light", ds)]
        v[f"mcu/mem/mh/{ds}/peak"] = fmt(int(mh["peak_bytes"]), 0)
        v[f"mcu/mem/mh/{ds}/input"] = fmt(int(mh["float_input_bytes"]), 0)
        v[f"mcu/mem/mh/{ds}/int8peak"] = fmt(int(mh["int8_peak_bytes"]), 0)
        v[f"mcu/mem/mh/{ds}/arena"] = fmt(int(mh["arena_bytes"]), 0)
        v[f"mcu/mem/lw/{ds}/peak"] = fmt(int(lw["peak_bytes"]), 0)
        v[f"mcu/mem/lw/{ds}/arena"] = fmt(int(lw["arena_bytes"]), 0)
        v[f"mcu/mem/lw/{ds}/peak/kb"] = kb(int(lw["peak_bytes"]))
        v[f"mcu/mem/lw/{ds}/arena/kb"] = kb(int(lw["arena_bytes"]))
        v[f"mcu/mem/lw/{ds}/share"] = pct(int(lw["peak_bytes"]) / int(lw["arena_bytes"]))
    ratio = [int(by[("micro-har", d)]["int8_peak_bytes"]) / int(by[("liteway-light", d)]["int8_peak_bytes"])
             for d in channels]
    v["mcu/mem/int8/ratio/min"], v["mcu/mem/int8/ratio/max"] = fmt(min(ratio), 2), fmt(max(ratio), 2)


def deployment_table(paper_dir: Path) -> None:
    """tables/deployment.tex: latency, arena, and flash of every full TFLM deployment per dataset."""
    import json

    from micro_har.benchmark import DATASETS as ALL
    exp = TFLM / "main" / "experiments"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from paper_models import MAIN  # MicroHAR (full mixing), or its stand-in until all deployments exist
    models = [(MAIN, "MicroHAR"), ("liteway-light", "LITEWAY-Light"), ("liteway", "LITEWAY"),
              ("tinierhar", "TinierHAR"), ("mlp-har", "MLP-HAR"), ("tinyhar", "TinyHAR"), ("cnn-har", "CNN-HAR")]
    num = lambda x: fmt(x, 0) if x >= 100 else fmt(x, 1)  # noqa: E731
    # Random forest: plain C firmware, not TFLM (Sec. 5.3); RAM is its working buffers. Not bolded, as in Tab. 4,
    # where bold marks the best neural model. Missing from the CSV: does not fit the flash.
    forest = {r["dataset"]: r for r in csv.DictReader((RESULTS / "nrf5340_forest.csv").open())}
    lines = []
    for ds in sorted(ALL, key=lambda d: (d.C, d.T)):
        values, cells = {}, {}
        for model, _ in models:
            r = json.loads((exp / model / f"{ds.id}.json").read_text())
            if r["status"] in ("runs_within_window", "runs_slower_than_window"):
                values[model] = (r["mean_ms"], r["memory"]["tensor_arena_used_bytes"] / 1024, r["flash_bytes"] / 1024)
            elif r["status"] == "memory_does_not_fit":  # RAM or flash, Sec. 6.3 names which
                cells[model] = "-- & -- & --"
            else:
                raise SystemExit(f"TFLM {model} {ds.id}: {r['status']}")
        # Bold: the lowest value per metric among the deployments that fit (compared as printed).
        best = [min(float(num(x[i]).replace("{,}", "")) for x in values.values()) for i in range(3)]
        for model, x in values.items():
            parts = []
            for i, value in enumerate(x):
                text = num(value)
                if float(text.replace("{,}", "")) == best[i]:
                    text = f"\\textbf{{{text}}}"
                if i == 0 and value > 1500:
                    text += "$^\\dagger$"
                parts.append(text)
            cells[model] = " & ".join(parts)
        f = forest.get(ds.id)
        # Bold as in Tab. 4: the forest only where it is lower than every neural deployment that fits.
        rf = (" & ".join(f"\\textbf{{{num(x)}}}" if float(num(x).replace("{,}", "")) < best[i] else num(x)
                         for i, x in enumerate((int(f["median_cycles"]) / (MHZ * 1e3), int(f["ram_bytes"]) / 1024,
                                                int(f["firmware_flash_bytes"]) / 1024))) if f else "-- & -- & --")
        lines.append(f"    {ds.name} & {ds.C} & " + " & ".join(cells[m] for m, _ in models) + f" & {rf} \\\\")
    models = models + [("random-forest", "Random forest")]
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{name}}}" for _, name in models)
    rules = "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(models)))
    sub = " & ".join(["Lat. & RAM & Flash"] * len(models))
    table = "\n".join([
        "% Generated by micro-har/mcu/paper_mcu.py. Do not edit.",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lr" + "rrr" * len(models) + "@{}}",
        "  \\toprule",
        f"  & & {head} \\\\",
        f"  {rules}",
        f"  Dataset & $C$ & {sub} \\\\",
        "  \\midrule",
        *lines,
        "  \\bottomrule",
        "\\end{tabular*}",
        "",
    ])
    (paper_dir / "tables" / "deployment.tex").write_text(table)


def micro_har(v: dict[str, str]) -> None:
    """MicroHAR measured on all paper datasets (mcu/results/nrf5340_cmsisnn_micro.csv, `gen_ops.py --set micro`).

    MicroHAR was not used to fit the latency model, so these totals are a held-out test of it. Both layouts are
    measured: the deployment layout (`microhar`) and the direct export (`microhar_unfold`, Sec. 7 memory layout).
    """
    from micro_har.benchmark import DATASETS as ALL
    rows = rows_of(RESULTS / "nrf5340_cmsisnn_micro.csv")
    cyc = {(r["model"], r["dataset"], r["name"]): int(r["median_cycles"]) for r in rows}
    err, op_err, speedup, stem1 = {}, [], {}, [0.0, 0.0]
    ms = lambda c: c / MHZ / 1e3  # noqa: E731
    for ds in ALL:
        tot = {}
        for model, fold in (("microhar", True), ("microhar_unfold", False)):
            ops = latency.micro_har_ops(ds.T, ds.C, ds.K, fold=fold)
            meas = [cyc[(model, ds.id, o.name)] for o in ops]
            tot[model] = (sum(meas), sum(latency.cycles(o) for o in ops))
            if fold:
                op_err += [abs(latency.cycles(o) / m - 1) for o, m in zip(ops, meas)]
                for o, m in zip(ops, meas):
                    if o.name.startswith("stem1"):
                        stem1[0] += m
                        stem1[1] += latency.cycles(o)
        m, p = tot["microhar"]
        err[ds.id] = p / m - 1
        speedup[ds.id] = tot["microhar_unfold"][0] / m
        if ds.id == "uci_har":  # same window and channels as the running example of the paper
            v["mcu/mh/uci_har/ms"] = fmt(ms(m))
            v["mcu/mh/uci_har/est"] = fmt(ms(p))
            v["mcu/mh/uci_har/unfold/ms"] = fmt(ms(tot["microhar_unfold"][0]))
    names = {d.id: d.name for d in ALL}
    v["mcu/mh/datasets/n"] = str(len(err))
    v["mcu/mh/ops/n"] = fmt(sum(1 for r in rows if r["model"] == "microhar"), 0)
    v["mcu/mh/err/min"] = f"{100 * min(abs(e) for e in err.values()):.1f}"
    v["mcu/mh/err/max"] = f"{100 * max(abs(e) for e in err.values()):.1f}"
    v["mcu/mh/err/mean"] = f"{100 * statistics.mean(abs(e) for e in err.values()):.1f}"
    v["mcu/mh/op/mederr"] = f"{100 * statistics.median(op_err):.1f}"
    v["mcu/mh/stem1/err"] = pct(1 - stem1[1] / stem1[0])
    lo, hi = min(speedup, key=speedup.get), max(speedup, key=speedup.get)
    v["mcu/mh/fold/min"], v["mcu/mh/fold/max"] = fmt(speedup[lo], 2), fmt(speedup[hi], 2)
    v["mcu/mh/fold/min/dataset"], v["mcu/mh/fold/max/dataset"] = names[lo], names[hi]
    v["mcu/mh/fold/mean"] = fmt(statistics.mean(speedup.values()), 2)
    # Layout gain for MicroHAR itself (full mixing), estimated with the cost model, folded against unfolded kernels.
    from micro_har.benchmark import DATASETS as BENCH
    est = [sum(latency.cycles(o) for o in latency.micro_har_ops(d.T, d.C, d.K, fold=False, full_mix=True))
           / sum(latency.cycles(o) for o in latency.micro_har_ops(d.T, d.C, d.K, fold=True, full_mix=True))
           for d in BENCH]
    v["mcu/full/fold/est/min"], v["mcu/full/fold/est/max"] = fmt(min(est), 2), fmt(max(est), 2)


# MAC-versus-latency figure of LITEWAY-Light (Table 1 before): components in the order of the text.
FIGURE_COMPONENTS = {"projection": "Fusion projection", "dwaxis": "Per-channel depthwise",
                     "shortcuts": "Shortcuts", "nonfused": "Unfused operators", "rest": "Other"}
FIGURE_DATASETS = ("uci_har", "pamap2")


def liteway_figure(shares: list[dict], out: Path) -> None:
    """Share of MACs against share of measured latency per component of LITEWAY-Light, one panel per dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="ticks", context="paper", font_scale=0.7)
    df = pd.DataFrame(shares)
    order = list(FIGURE_COMPONENTS.values())
    palette = {"MACs": "#b4b4b4", "Latency": "#2a6f97"}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, (name, sub) in zip(axes, df.groupby("dataset", sort=False)):
        ax.grid(axis="y", color="0.9", linewidth=0.4, zorder=0)
        sns.barplot(data=sub, x="component", y="share", hue="measure", order=order, hue_order=list(palette),
                    palette=palette, saturation=1, edgecolor="none", width=0.8, gap=0.06, ax=ax, legend=False,
                    zorder=2)
        for container, color in zip(ax.containers, ("0.4", palette["Latency"])):
            ax.bar_label(container, labels=[f"{w:.0f}" for w in container.datavalues], padding=1,
                         fontsize=4.4, color=color)
        ax.set_title(name, fontsize=6, pad=2, fontweight="bold")
        ax.set_ylim(0, 70)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_xlabel("")
        ax.set_ylabel("Share (%)" if ax is axes[0] else "", fontsize=5.5, labelpad=1)
        ax.tick_params(axis="y", labelsize=5, length=1.5, pad=1)
        ax.tick_params(axis="x", labelsize=5.2, length=0, pad=1.5)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        sns.despine(ax=ax)
    handles = [matplotlib.patches.Patch(color=c, label=k) for k, c in palette.items()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=5.4, handlelength=1,
               handleheight=0.7, columnspacing=1.2, bbox_to_anchor=(0.54, 1.0))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.84, bottom=0.3, wspace=0.08)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# Kernel figure, panel (a): kernel families with MACs, measured on the grid the latency model is fitted on.
FIGURE_KERNELS = [("CONV 1x1", "Conv. $1{\\times}1$", "convolution"), ("CONV 1x1 strided", "Conv. $1{\\times}1$, stride 2", "convolution"),
                  ("CONV", "Conv. $k{\\times}1$", "convolution"), ("FC", "Fully connected", "convolution"),
                  ("DW mult4k time", "Depthwise, $4n$, $k{\\times}1$", "depthwise"),
                  ("DW mult4k", "Depthwise, $4n$, other", "depthwise"), ("DW mult1", "Depthwise, 1 filter", "depthwise"),
                  ("DW multX", "Depthwise, other", "depthwise")]
# Panel (b): held-out models, colors as in the results figure.
# Both exports of LITEWAY-Light (deployment layout and as released) share one entry.
# MicroHAR-Fast is left out, the paper shows it only in the ablations.
FIGURE_MODELS = {"full": ("MicroHAR", "#e08a3c"), "lw": ("LITEWAY-Light", "#8eaad0"), "cnn": ("CNN-HAR", "#7c7c7c")}


def kernel_figure(per_mac: dict, points: list[dict], out: Path) -> None:
    """(a) Measured cycles per MAC per kernel family on the grid. (b) Predicted against measured whole-model latency."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="ticks", context="paper", font_scale=0.7)
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.65), gridspec_kw={"width_ratios": [1.25, 1]})
    # Color: many inputs per output (convolution, fully connected) or few (depthwise). Hatch: no optimized kernel.
    levels = {"convolution": "#2a6f97", "depthwise": "#b4b4b4"}
    generic = {"DW multX"}
    rows = [(label, statistics.median(per_mac[key]), level) for key, label, level in FIGURE_KERNELS if per_mac.get(key)]
    y = range(len(rows))
    a.grid(axis="x", color="0.9", linewidth=0.4, zorder=0)
    bars = a.barh(list(y), [r[1] for r in rows], color=[levels[r[2]] for r in rows], height=0.7, zorder=2)
    keys = [key for key, _, _ in FIGURE_KERNELS if per_mac.get(key)]
    for bar, key in zip(bars, keys):
        if key in generic:
            bar.set_hatch("////")
            bar.set_edgecolor("white")
            bar.set_linewidth(0)
    for i, (_, val, _) in enumerate(rows):
        a.text(val + 0.8, i, f"{val:.1f}", va="center", fontsize=4.4, color="0.3")
    a.set_yticks(list(y), [r[0] for r in rows])
    a.invert_yaxis()
    a.set_xlim(0, 50)
    a.set_xticks([0, 10, 20, 30, 40])
    a.set_xlabel("Cycles per MAC", fontsize=5.5, labelpad=1)
    a.tick_params(axis="y", labelsize=5, length=0, pad=2)
    a.tick_params(axis="x", labelsize=5, length=1.5, pad=1)
    a.set_title("(a) Single layers: fit", fontsize=6, pad=5, fontweight="bold")
    handles = [matplotlib.patches.Patch(color=levels["convolution"], label="conv., fully conn."),
               matplotlib.patches.Patch(color=levels["depthwise"], label="depthwise"),
               matplotlib.patches.Patch(facecolor=levels["depthwise"], edgecolor="white", hatch="////", linewidth=0,
                                        label="not optimized")]
    a.legend(handles=handles, fontsize=4.6,
             frameon=False, loc="upper right", handlelength=0.9, handleheight=0.6, borderaxespad=0.1)
    sns.despine(ax=a, left=True)

    lo = min(min(p["measured"], p["predicted"], p["mac_predicted"]) for p in points) / 1.5
    hi = max(max(p["measured"], p["predicted"], p["mac_predicted"]) for p in points) * 1.5
    b.plot([lo, hi], [lo, hi], color="0.6", linewidth=0.5, linestyle=(0, (2, 2)), zorder=1)
    for tag, (label, color) in FIGURE_MODELS.items():
        pts = [p for p in points if p["model"] in ((tag, "lwfold") if tag == "lw" else (tag,))]
        b.scatter([p["measured"] for p in pts], [p["predicted"] for p in pts], s=7, color=color, edgecolor="black",
                  linewidth=0.25, label=label, zorder=2)
        # The same models predicted from MACs alone: hollow markers in the model's color.
        b.scatter([p["measured"] for p in pts], [p["mac_predicted"] for p in pts], s=7, facecolor="none",
                  edgecolor=color, linewidth=0.5, marker="^", zorder=1.5)
    b.scatter([], [], s=7, facecolor="none", edgecolor="0.4", linewidth=0.5, marker="^", label="MACs only")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lo, hi)
    b.set_ylim(lo, hi)
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xlabel("Measured (ms)", fontsize=5.5, labelpad=1)
    b.set_ylabel("Predicted (ms)", fontsize=5.5, labelpad=1)
    b.tick_params(axis="both", labelsize=5, length=1.5, pad=1)
    b.set_title("(b) Whole models: test", fontsize=6, pad=5, fontweight="bold")
    b.legend(fontsize=4.2, frameon=False, loc="upper left", handletextpad=0.1, borderaxespad=0.1, markerscale=0.8,
             labelspacing=0.3)
    sns.despine(ax=b)
    # Panel (b) square, both panels spanning the same height: place the axes by hand in figure fractions.
    W, H = fig.get_size_inches()
    bottom, top, right, gap = 0.2, 0.87, 0.99, 0.13
    side = (top - bottom) * H / W
    b.set_position([right - side, bottom, side, top - bottom])
    a.set_position([0.235, bottom, right - side - gap - 0.235, top - bottom])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    args = ap.parse_args()

    grid = measured(RESULTS / "nrf5340_cmsisnn_grid.csv", gen_ops.grid())
    grid += measured(RESULTS / "nrf5340_cmsisnn_stemgrid.csv", gen_ops.stemgrid())  # findings 14.16
    ops = rows_of(RESULTS / "nrf5340_cmsisnn_ops.csv")
    v: dict[str, str] = {}

    v["mcu/clock"] = str(MHZ)
    v["mcu/runs"] = "9"
    v["mcu/grid/n"] = fmt(len(grid), 0)

    points = validation(v)
    # MAC-only baseline for panel (b): latency proportional to MACs, with its one cost per MAC fitted on these
    # held-out models themselves (geometric mean of measured cycles per MAC), the best case for a MAC count.
    import math
    cpm = math.exp(statistics.mean(math.log(p["measured"] * MHZ * 1e3 / p["macs"]) for p in points))
    for p in points:
        p["mac_predicted"] = cpm * p["macs"] / MHZ / 1e3
    mac_err = [abs(p["mac_predicted"] / p["measured"] - 1) for p in points]
    v["mcu/val/mac/cpm"] = fmt(cpm, 1)
    v["mcu/val/mac/mederr"] = f"{100 * statistics.median(mac_err):.0f}"
    v["mcu/val/mac/maxerr"] = f"{100 * max(mac_err):.0f}"

    # Kernel table: fitted cost terms and measured cycles per MAC on the grid.
    per_mac = defaultdict(list)
    n_grid = defaultdict(int)
    for op, cyc, _ in grid:
        n_grid[op.kernel()] += 1
        if op.macs:
            per_mac[op.kernel()].append(cyc / op.macs)
    lines = []
    for key, label, fn in KERNELS:
        fixed, pix, elem, mac = latency.COEFFS[key]
        conv_like = key.startswith(("CONV", "DW"))
        call = fixed if conv_like else fixed + pix  # elementwise and pooling ops have one output position per call
        cpm = per_mac.get(key)
        # Columns in the order of the latency model: per call, per position, per MAC, per element.
        cells = [fmt(call, 0), fmt(pix, 0) if conv_like else "--", fmt(mac, 1) if mac else "--",
                 fmt(elem, 0), fmt(statistics.median(cpm)) if cpm else "--"]
        lines.append(f"    {label} & {fn} & {n_grid[key]} & " + " & ".join(cells) + " \\\\")
        tag = key.lower().replace(" ", "")
        v[f"mcu/k/{tag}/call"] = fmt(call, 0)
        v[f"mcu/k/{tag}/position"] = fmt(pix, 0)
        v[f"mcu/k/{tag}/elem"] = fmt(elem, 0)
        v[f"mcu/k/{tag}/mac"] = fmt(mac, 1)
        v[f"mcu/k/{tag}/n"] = str(n_grid[key])
        if cpm:
            v[f"mcu/k/{tag}/cpm/median"] = fmt(statistics.median(cpm))
    table = "\n".join([
        "% Generated by micro-har/mcu/paper_mcu.py. Do not edit.",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}",
        "  \\toprule",
        "  & & & \\multicolumn{4}{c}{Fitted cycles} & Measured \\\\",
        "  \\cmidrule(lr){4-7}",
        "  Operator & Kernel & $n$ & $f$, per call & $a$, per position & $b$, per MAC & $c$, per element & cycles / MAC \\\\",
        "  \\midrule",
        *lines,
        "  \\bottomrule",
        "\\end{tabular*}",
        "",
    ])

    # Same layer, two kernels: a full k=5 convolution 8 -> 8 against a depthwise-separable block, 38 x 9 positions.
    full, _, _ = latency.conv("full", "", 38, 9, 8, 8, 5)
    dwk, _, _ = latency.dw("dw", "", 38, 9, 8, 5)
    pw, _, _ = latency.conv("pw", "", 38, 9, 8, 8, 1, ph=0)
    v["mcu/ex/full/macs"] = fmt(full.macs / 1e3) + "k"
    v["mcu/ex/sep/macs"] = fmt((dwk.macs + pw.macs) / 1e3) + "k"
    v["mcu/ex/full/ms"] = fmt(latency.cycles(full) / MHZ / 1e3, 2)
    v["mcu/ex/sep/ms"] = fmt((latency.cycles(dwk) + latency.cycles(pw)) / MHZ / 1e3, 2)
    v["mcu/ex/macratio"] = fmt(full.macs / (dwk.macs + pw.macs))
    v["mcu/ex/msratio"] = fmt(latency.cycles(full) / (latency.cycles(dwk) + latency.cycles(pw)), 2)

    # Probes: fusion as depthwise 1 x D convolution with multiplier r, and REDUCE_MAX against MAX_POOL_2D.
    probe = {(r["dataset"], r["name"]): int(r["median_cycles"]) for r in ops if r["model"] == "probe"}
    for r in (4, 6, 8):
        v[f"mcu/probe/pamap2/mult{r}/ms"] = fmt(probe[("pamap2", f"fusion dw 1xD mult{r}")] / MHZ / 1e3)
    v["mcu/probe/reducemax/ms"] = fmt(probe[("uci_har", "reduce_max 19x48")] / MHZ / 1e3, 2)
    v["mcu/probe/maxpool/ms"] = fmt(probe[("uci_har", "maxpool 19x48")] / MHZ / 1e3, 2)
    v["mcu/probe/reducemax/ratio"] = fmt(probe[("uci_har", "reduce_max 19x48")] / probe[("uci_har", "maxpool 19x48")], 0)

    # LITEWAY-Light as released, operator by operator.
    shares: list[dict] = []  # rows of the MAC-versus-time figure
    for ds, name in DATASETS.items():
        rs = [r for r in ops if r["model"] == "liteway" and r["dataset"] == ds]
        cyc = sum(int(r["median_cycles"]) for r in rs)
        macs = sum(int(r["macs"]) for r in rs)
        v[f"mcu/lw/{ds}/ms"] = fmt(cyc / MHZ / 1e3)
        v[f"mcu/lw/{ds}/macs"] = fmt(macs / 1e3) + "k"
        v[f"mcu/lw/{ds}/cpm"] = fmt(cyc / macs)
        v[f"mcu/lw/{ds}/ops"] = str(len(rs))

        def share(pred, key: str) -> None:
            sel = [r for r in rs if pred(r)]
            t = sum(int(r["median_cycles"]) for r in sel) / cyc
            m = sum(int(r["macs"]) for r in sel) / macs
            v[f"mcu/lw/{ds}/{key}/time"] = pct(t)
            v[f"mcu/lw/{ds}/{key}/macs"] = pct(m)
            if key in FIGURE_COMPONENTS and ds in FIGURE_DATASETS:
                shares.extend([{"dataset": name, "component": FIGURE_COMPONENTS[key], "measure": "MACs", "share": 100 * m},
                           {"dataset": name, "component": FIGURE_COMPONENTS[key], "measure": "Latency", "share": 100 * t}])

        share(lambda r: r["name"].startswith("sctm pw"), "projection")
        share(lambda r: r["kind"] == "DW" and not r["name"].startswith("sctm"), "dwaxis")
        share(lambda r: r["group"] == "shortcuts", "shortcuts")
        share(lambda r: r["kind"] == "ADD", "adds")
        nonfused = ("LEAKYRELU", "LUT", "TRANSPOSE", "MUL", "SOFTMAX")
        share(lambda r: r["kind"] in nonfused, "nonfused")
        share(lambda r: not (r["name"].startswith("sctm pw") or r["group"] == "shortcuts" or r["kind"] in nonfused
                             or (r["kind"] == "DW" and not r["name"].startswith("sctm"))), "rest")
        dws = [r for r in rs if r["kind"] == "DW" and not r["name"].startswith("sctm")]
        v[f"mcu/lw/{ds}/dwaxis/cpm"] = fmt(sum(int(r["median_cycles"]) for r in dws) / sum(int(r["macs"]) for r in dws))
        pws = [r for r in rs if r["name"].startswith("sctm pw")]
        v[f"mcu/lw/{ds}/projection/cpm"] = fmt(sum(int(r["median_cycles"]) for r in pws) / sum(int(r["macs"]) for r in pws))
    lw_cpm = [float(v[f"mcu/lw/{ds}/cpm"].replace("{,}", "")) for ds in DATASETS]
    v["mcu/lw/cpm/min"], v["mcu/lw/cpm/max"] = fmt(min(lw_cpm)), fmt(max(lw_cpm))

    micro_har(v)
    tflm(v)
    memory(v)

    out = args.paper_dir / "variables-mcu.tex"
    out.write_text("% Generated by micro-har/mcu/paper_mcu.py. Do not edit.\n"
                   + "".join(f"\\nvdef{{{k}}}{{{val}}}\n" for k, val in v.items()))
    (args.paper_dir / "tables").mkdir(exist_ok=True)
    (args.paper_dir / "tables" / "kernels.tex").write_text(table)
    deployment_table(args.paper_dir)
    liteway_figure(shares, args.paper_dir / "figures" / "liteway.pdf")
    kernel_figure(per_mac, points, args.paper_dir / "figures" / "kernels.pdf")
    print(f"wrote {len(v)} numbers to {out} and the kernel table to {args.paper_dir / 'tables' / 'kernels.tex'}")


if __name__ == "__main__":
    main()
