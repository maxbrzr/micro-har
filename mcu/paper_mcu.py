"""Write the MCU operator-cost numbers and the kernel table of the paper (Section 3) from the measurements in mcu/results.

    uv run python mcu/paper_mcu.py --paper-dir ../NanoHAR

Writes `variables-mcu.tex` (keys `mcu/...`, used as \\nv{mcu/...}) and `tables/kernels.tex`. Every number comes from
mcu/results/*.csv (on-device cycles, nRF5340 application core at 128 MHz) and the fitted coefficients in
src/nano_har/latency.py (refit with mcu/fit_latency.py --write).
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

from nano_har import latency  # noqa: E402

RESULTS = Path(__file__).parent / "results"
MHZ = latency.CLOCK_MHZ
VALIDATE = ("liteway", "nanohar")  # the models the paper validates the latency model on
DATASETS = {"wisdm": "WISDM", "uci_har": "UCI-HAR", "hugadb": "HuGaDB", "pamap2": "PAMAP2"}

# Kernel family -> (row label, what runs on the M33 in the toolchain we use).
KERNELS = [
    ("CONV", "Convolution, $k > 1$", "\\texttt{arm\\_convolve\\_s8}"),
    ("CONV 1x1", "Convolution $1{\\times}1$, stride 1", "\\texttt{arm\\_convolve\\_1x1\\_s8\\_fast}"),
    ("CONV 1x1 strided", "Convolution $1{\\times}1$, stride 2", "\\texttt{arm\\_convolve\\_1x1\\_s8}"),
    ("DW mult1", "Depthwise, multiplier 1", "\\texttt{arm\\_depthwise\\_conv\\_s8\\_opt}"),
    ("DW mult4k", "Depthwise, multiplier $4n$", "\\texttt{arm\\_depthwise\\_conv\\_s8}"),
    ("DW multX", "Depthwise, other multiplier", "\\texttt{arm\\_depthwise\\_conv\\_s8}"),
    # FC is left out: the firmware passed the output count in the wrong field until 2026-11-17, so the FC
    # measurements computed one output per row. Re-measure before adding it back.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    args = ap.parse_args()

    grid = measured(RESULTS / "nrf5340_cmsisnn_grid.csv", gen_ops.grid())
    models = measured(RESULTS / "nrf5340_cmsisnn_ops.csv", gen_ops.models())
    ops = rows_of(RESULTS / "nrf5340_cmsisnn_ops.csv")
    v: dict[str, str] = {}

    v["mcu/clock"] = str(MHZ)
    v["mcu/runs"] = "9"
    v["mcu/grid/n"] = fmt(sum(1 for op, _, _ in grid if op.kind != "FC"), 0)
    v["mcu/heldout/n"] = fmt(sum(1 for _, _, o in models if o.model in VALIDATE), 0)

    # Held-out validation: whole-model totals of LITEWAY-Light and NanoHAR on the four datasets.
    totals = defaultdict(lambda: [0.0, 0.0])
    op_err = []
    for op, cyc, o in models:
        if o.model in VALIDATE:
            totals[(o.model, o.dataset)][0] += cyc
            totals[(o.model, o.dataset)][1] += latency.cycles(op)
            op_err.append(abs(latency.cycles(op) / cyc - 1))
    errs = [abs(p / m - 1) for m, p in totals.values()]
    v["mcu/val/models/n"] = str(len(totals))
    v["mcu/val/total/maxerr"] = pct(max(errs))
    v["mcu/val/total/mederr"] = pct(statistics.median(errs))
    v["mcu/val/op/mederr"] = pct(statistics.median(op_err))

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
        cells = [fmt(call, 0), fmt(pix, 0) if conv_like else "--", fmt(elem, 0),
                 fmt(mac, 1) if mac else "--", fmt(statistics.median(cpm)) if cpm else "--"]
        lines.append(f"    {label} & {fn} & {n_grid[key]} & " + " & ".join(cells) + " \\\\")
        tag = key.lower().replace(" ", "")
        v[f"mcu/k/{tag}/call"] = fmt(call, 0)
        v[f"mcu/k/{tag}/position"] = fmt(pix, 0)
        v[f"mcu/k/{tag}/elem"] = fmt(elem, 0)
        v[f"mcu/k/{tag}/mac"] = fmt(mac, 1)
        if cpm:
            v[f"mcu/k/{tag}/cpm/median"] = fmt(statistics.median(cpm))
    table = "\n".join([
        "% Generated by nano-har/mcu/paper_mcu.py. Do not edit.",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}",
        "  \\toprule",
        "  & & & \\multicolumn{4}{c}{Fitted cycles} & Measured \\\\",
        "  \\cmidrule(lr){4-7}",
        "  Operator & Kernel & $n$ & per call & per position & per element & per MAC & cycles / MAC \\\\",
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
            v[f"mcu/lw/{ds}/{key}/time"] = pct(sum(int(r["median_cycles"]) for r in sel) / cyc)
            v[f"mcu/lw/{ds}/{key}/macs"] = pct(sum(int(r["macs"]) for r in sel) / macs)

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

    out = args.paper_dir / "variables-mcu.tex"
    out.write_text("% Generated by nano-har/mcu/paper_mcu.py. Do not edit.\n"
                   + "".join(f"\\nvdef{{{k}}}{{{val}}}\n" for k, val in v.items()))
    (args.paper_dir / "tables").mkdir(exist_ok=True)
    (args.paper_dir / "tables" / "kernels.tex").write_text(table)
    print(f"wrote {len(v)} numbers to {out} and the kernel table to {args.paper_dir / 'tables' / 'kernels.tex'}")


if __name__ == "__main__":
    main()
