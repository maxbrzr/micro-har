"""Fit the per-kernel latency model on the kernel grid and validate it on the measured model operators.

    uv run python mcu/fit_latency.py            # fit, print, validate
    uv run python mcu/fit_latency.py --write    # also write the coefficients into src/micro_har/latency.py

cycles = fixed + a * output pixels + b * output elements + c * MACs per kernel type, fitted with non-negative
least squares on relative error (each operator weighted by 1 / measured cycles), so small and large operators count
alike. Validation: the model operator lists of docs/notes/findings.md section 8, which the fit never sees.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).parent))
import gen_ops  # noqa: E402

from micro_har import latency  # noqa: E402

RESULTS = Path(__file__).parent / "results"
LATENCY_PY = Path(latency.__file__)


def to_latency_op(o) -> latency.Op:
    names = {f.name for f in fields(latency.Op)}
    return latency.Op(**{k: v for k, v in vars(o).items() if k in names})


def measured(path: Path, ops) -> list[tuple[latency.Op, int, object]]:
    by_key = {(o.model, o.dataset, o.name): o for o in ops}
    out = []
    for r in csv.DictReader(path.open()):
        o = by_key[(r["model"], r["dataset"], r["name"])]
        out.append((to_latency_op(o), int(r["median_cycles"]), o))
    return out


def fit(rows) -> dict[str, tuple[float, float, float, float]]:
    groups = defaultdict(list)
    for op, cyc, _ in rows:
        groups[op.kernel()].append((op, cyc))
    coeffs = {}
    for kernel, items in sorted(groups.items()):
        X = np.array([[1.0, *op.features()] for op, _ in items])
        y = np.array([c for _, c in items], float)
        w = 1.0 / y
        c, _ = nnls(X * w[:, None], y * w)
        coeffs[kernel] = tuple(float(v) for v in c)
    return coeffs


def report(rows, coeffs, label: str) -> None:
    latency.COEFFS.clear()
    latency.COEFFS.update(coeffs)
    errs = defaultdict(list)
    for op, cyc, _ in rows:
        errs[op.kernel()].append(latency.cycles(op) / cyc - 1)
    print(f"\n{label}: relative error per operator")
    print(f"{'kernel':18s} {'n':>4s} {'median |err|':>12s} {'90th pct':>9s} {'max':>6s}")
    for k, e in sorted(errs.items()):
        a = np.abs(e)
        print(f"{k:18s} {len(a):4d} {np.median(a):12.0%} {np.percentile(a, 90):9.0%} {a.max():6.0%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    grid = measured(RESULTS / "nrf5340_cmsisnn_grid.csv", gen_ops.grid())
    # Stem-1-shaped depthwise layers (multiplier, kernel along time), findings 14.16.
    grid += measured(RESULTS / "nrf5340_cmsisnn_stemgrid.csv", gen_ops.stemgrid())
    coeffs = fit(grid)
    print(f"{'kernel':18s} {'fixed':>8s} {'/pixel':>8s} {'/element':>9s} {'/MAC':>7s}")
    for k, (a, b, c, d) in coeffs.items():
        print(f"{k:18s} {a:8.0f} {b:8.1f} {c:9.1f} {d:7.2f}")
    report(grid, coeffs, "grid (fit)")
    models = measured(RESULTS / "nrf5340_cmsisnn_ops.csv", gen_ops.models())
    report(models, coeffs, "model operators (held out)")
    totals = defaultdict(lambda: [0.0, 0.0])
    for op, cyc, o in models:
        if o.model != "probe":
            totals[(o.model, o.dataset)][0] += cyc
            totals[(o.model, o.dataset)][1] += latency.cycles(op)
    print("\nmodel totals (held out): measured -> predicted ms at 128 MHz")
    for (m, ds), (meas, pred) in sorted(totals.items()):
        print(f"  {m:13s} {ds:8s} {meas / 128e3:8.2f} -> {pred / 128e3:8.2f}  ({pred / meas - 1:+.0%})")
    if args.write:
        body = ",\n".join(f'    "{k}": ({a:.1f}, {b:.2f}, {c:.2f}, {d:.3f})' for k, (a, b, c, d) in coeffs.items())
        text = LATENCY_PY.read_text()
        text = re.sub(r"COEFFS: dict\[str, tuple\[float, float, float, float\]\] = \{.*?\n\}|"
                      r"COEFFS: dict\[str, tuple\[float, float, float, float\]\] = \{\}",
                      "COEFFS: dict[str, tuple[float, float, float, float]] = {\n" + body + ",\n}", text, flags=re.S)
        LATENCY_PY.write_text(text)
        print(f"\nwrote {len(coeffs)} kernels to {LATENCY_PY}")


if __name__ == "__main__":
    main()
