"""Analytical parameter and MAC counts for NanoHAR and two reference models (no PyTorch needed).

Conventions, applied identically to all models:
  * BatchNorm is excluded (it folds into the preceding layer for deployment).
  * Elementwise ops (activations, gating products, residual adds, max/avg pooling) are not
    counted; the attention-pooling score and weighted sum are.
  * Shapes: one window of T time steps x D sensor channels, C classes.

These are estimates of work, not of latency: HARena (2026) shows MAC counts rank MCU latency
well (Spearman 0.97) but throughput per MAC differs up to 13x between architectures.

References:
  CNN-HAR       Yang et al., IJCAI 2015; as ported in HARena (adaptive temporal pooling).
  LITEWAY-Light Nshimyimana et al., ISWC 2026; from models/LITEWAYlight.py in the released code.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

from .config import NanoHARConfig


@dataclass(frozen=True)
class Cost:
    params: int
    macs: int


def _out_len(t: int, k: int, stride: int) -> int:
    return (t + 2 * (k // 2) - k) // stride + 1


def nano_har(T: int, D: int, C: int, config: NanoHARConfig | None = None, **overrides) -> Cost:
    """Parameters (BN excluded) and MACs of `nano_har.NanoHAR` for one window."""
    cfg = replace(config or NanoHARConfig(), **overrides)
    c1, c2, k, gk = cfg.stem_width, cfg.width, cfg.kernel, cfg.gate_kernel
    p = m = 0

    t = _out_len(T, k, 2)                                   # 1 stem 1
    if cfg.full_stem:
        p += k * c1 + c1;           m += (k * c1 + c1) * t * D
    else:
        p += k + 2 * c1;            m += (k + 2 * c1) * t * D
    t = _out_len(t, k, 2)                                   # 2 stem 2
    p += k * c1 + 2 * c1 * c2;      m += (k * c1 + 2 * c1 * c2) * t * D
    t = _out_len(t, k, 2)                                   # 3 mixing block(s)
    p += cfg.n_mix * (k * c2 + c2 * c2)
    m += cfg.n_mix * (k * c2 + c2 * c2) * t * D
    if cfg.gate:                                            # 4 tied-gate highway
        p += gk * c2 + c2 * c2 + c2; m += (gk * c2 + c2 * c2) * t * D
    p += c2;                        m += 2 * c2 * t * D    # 5 sensor pooling
    p += 2 * c2 * cfg.rank;         m += 2 * c2 * cfg.rank * D   # 6 squeeze
    p += cfg.rank * D * cfg.unify + cfg.unify               # 7 unification
    m += cfg.rank * D * cfg.unify
    p += cfg.unify * C + C;         m += cfg.unify * C     # 8 classifier
    return Cost(p, m)


def liteway_light(T: int, D: int, C: int, F: int = 4, H: int = 16) -> Cost:
    """LITEWAY-Light with its released defaults (nb_filters=4, nb_units_gru=16)."""
    p = m = 0
    t = _out_len(T, 5, 2)                                    # stem 1: strided DW + PW + shortcut
    p += 6 + 2 * F;                 m += (5 + 2 * F) * t * D
    t = _out_len(t, 5, 2)                                    # stem 2
    p += 6 * F + 4 * F * F;         m += (5 * F + 4 * F * F) * t * D
    p += 4 * (12 * F);              m += 4 * 10 * F * t * D  # 4 depthwise-only blocks
    fin = 2 * F * D                                          # flattened maps x sensors
    p += 5 * fin;                   m += 5 * fin * t        # SCTM depthwise
    p += fin * H;                   m += 2 * fin * H * t    # shared 1x1 projection, used twice
    g = 2 * H                                                # concatenated output features
    p += g + 1;                     m += 2 * g * t          # attention pooling
    p += g * C + C;                 m += g * C              # classifier
    return Cost(p, m)


def cnn_har(T: int, D: int, C: int) -> Cost:
    """CNN-HAR: 50/40/20-map valid convs with 2x pooling, pooled to one step, 400-unit unification."""
    p = m = 0
    t = T - 4;          p += 5 * 50 + 50;       m += 5 * 50 * t * D
    t = t // 2 - 4;     p += 50 * 40 * 5 + 40;  m += 50 * 40 * 5 * t * D
    t = t // 2 - 2;     p += 40 * 20 * 3 + 20;  m += 40 * 20 * 3 * t * D
    p += 20 * D * 400 + 400;                    m += 20 * D * 400
    p += 400 * C + C;                           m += 400 * C
    return Cost(p, m)


# Input shapes in the range HARena evaluates (>= 50 time steps per window).
BENCHMARK_SHAPES: list[tuple[str, int, int, int]] = [
    ("6 ch, 3 s @ 50 Hz", 150, 6, 6),
    ("9 ch, 3 s @ 50 Hz", 150, 9, 12),
    ("45 ch, 3 s @ 25 Hz", 75, 45, 19),
    ("77 ch, 3 s @ 30 Hz", 90, 77, 18),
]


def table(shapes=BENCHMARK_SHAPES, config: NanoHARConfig | None = None) -> str:
    rows = [f"{'input':20s} {'model':14s} {'params':>8s} {'MACs':>9s} {'vs LITEWAY-Light':>22s}"]
    for name, T, D, C in shapes:
        ref = liteway_light(T, D, C)
        for label, cost in [
            ("CNN-HAR", cnn_har(T, D, C)),
            ("LITEWAY-Light", ref),
            ("NanoHAR", nano_har(T, D, C, config)),
        ]:
            rows.append(
                f"{name:20s} {label:14s} {cost.params:8d} {cost.macs / 1e3:8.1f}k "
                f"{cost.params / ref.params:7.2f}x p {cost.macs / ref.macs:7.2f}x MACs"
            )
        rows.append("")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Parameter / MAC estimates for NanoHAR and references.")
    ap.add_argument("-T", type=int, help="time steps per window")
    ap.add_argument("-D", type=int, help="sensor channels")
    ap.add_argument("-C", type=int, help="classes")
    ap.add_argument("--rank", type=int, default=NanoHARConfig.rank)
    ap.add_argument("--width", type=int, default=NanoHARConfig.width)
    ap.add_argument("--n-mix", type=int, default=NanoHARConfig.n_mix)
    args = ap.parse_args()
    cfg = NanoHARConfig(rank=args.rank, width=args.width, n_mix=args.n_mix)
    shapes = BENCHMARK_SHAPES
    if args.T and args.D and args.C:
        shapes = [(f"{args.D} ch, {args.T} steps", args.T, args.D, args.C)]
    print(table(shapes, cfg))


if __name__ == "__main__":
    main()
