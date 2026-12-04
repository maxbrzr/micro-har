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

from .config import NanoHARConfig, micro_har_config


@dataclass(frozen=True)
class Cost:
    params: int
    macs: int


def _out_len(t: int, k: int, stride: int) -> int:
    return (t + 2 * (k // 2) - k) // stride + 1


def nano_har(T: int, D: int, C: int, config: NanoHARConfig | None = None, **overrides) -> Cost:
    """Parameters (BN excluded) and MACs of `micro_har.NanoHAR` for one window (max pooling is free)."""
    cfg = replace(config or NanoHARConfig(), **overrides)
    D_in, D = D, cfg.encoded_channels(D)
    cfg = cfg.resolve(T, D)
    c1, c2, k, r = cfg.stem_width, cfg.width, cfg.kernel, cfg.virtual_sensors
    p = m = 0
    if D < D_in:                                            # 0 input projection D_in -> D, every time step
        p += D_in * D;              m += D_in * D * T

    t = _out_len(T, k, 2)                                   # 1 stem 1
    shortcut = int(cfg.stem_shortcut(1))
    p += k * c1 + shortcut * c1;    m += (k * c1 + shortcut * c1) * t * D
    t = _out_len(t, k, 2)                                   # 2 stem 2
    cost = k * c1 + (1 + int(cfg.stem_shortcut(2))) * c1 * c2
    p += cost;                      m += cost * t * D
    t_short = t                                             # short view length with early_short
    block = k * c2 * c2 if cfg.full_mix else k * c2 + c2 * c2  # 3 mixing block(s)
    fine = k * c2 + c2 * c2 if cfg.fine_mix else k * c2                # 2b fine blocks at T/4 (identity adds are free)
    p += fine * cfg.fine_blocks;    m += fine * cfg.fine_blocks * t * D
    for i, stride in enumerate([2] * (cfg.n_strides - 2) + [1] * (cfg.n_mix - 1)):
        t = _out_len(t, k, stride)
        p += block;                 m += block * t * D
        if i == cfg.n_strides - 3 + cfg.short_after and not cfg.early_short:
            t_short = t                                     # short view: after the strided (+ short_after) blocks
    if cfg.separable_fusion:                                # 4 sensor fusion, every time step
        fp, step = r * D + c2 * c2, c2 * r * D + c2 * c2 * r
    else:
        fp = c2 * r * D + (c2 * c2 * r if cfg.map_mixing else 0)
        step = fp
    p += fp                                                 # shared weights, both views
    m += step * (t_short + t if cfg.multi_scale else t)
    if cfg.attention_pool or cfg.view_pool == "attention":  # 5 attention over the (long) view instead of max
        p += c2 * r;                m += 2 * c2 * r * t
    pooled = c2 * r * (2 if cfg.mean_pool or cfg.multi_scale else 1)
    p += pooled * C + C;            m += pooled * C         # 6 classifier
    return Cost(p, m)


def micro_har(T: int, D: int, C: int, config: NanoHARConfig | None = None, **overrides) -> Cost:
    """MicroHAR: NanoHAR's cost model with MicroHAR's configuration."""
    return nano_har(T, D, C, config or micro_har_config(), **overrides)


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


def liteway(T: int, D: int, C: int, F: int = 4, H: int = 16) -> Cost:
    """LITEWAY (full) with its released defaults: same-length convs, max-pooled residual stems, depthwise blocks
    with squeeze-and-excitation, highway SCTM. Elementwise products (SE scaling, gates) are not counted as MACs."""
    p = m = 0
    t = T                                                    # stem 1: DW k5 + PW 1->F + 1x1 shortcut, then pool
    p += 6 + 4 * F;                 m += (5 + 2 * F) * t * D
    t //= 2                                                  # stem 2: DW k5 on F maps + PW F->2F + shortcut
    p += 6 * F + 2 * (2 * F * F + 2 * F); m += (5 * F + 4 * F * F) * t * D
    t //= 2
    c, r = 2 * F, max(1, 2 * F // 4)                         # 4 SE blocks on 2F maps
    p += 4 * (6 * c + (c * r + r) + (r * c + c));  m += 4 * (5 * c * t * D + 2 * c * r)
    fin = 2 * F * D
    p += 5 * fin;                   m += 5 * fin * t        # SCTM depthwise (no bias)
    p += fin * H;                   m += 2 * fin * H * t    # gate projection, applied to h and x
    g = 2 * H
    p += g + 1;                     m += g * t              # attention pooling
    p += g * C + C;                 m += g * C              # classifier
    return Cost(p, m)


def tinierhar(T: int, D: int, C: int, F: int = 4, H: int = 16, blocks: int = 4) -> Cost:
    """TinierHAR with its released defaults: residual depthwise-separable blocks (two max-pooled), a bidirectional
    GRU over the flattened maps x sensors, attention pooling. GRU MACs: 3 gates x (input + hidden) per direction."""
    p = m = 0
    t = T                                                    # block 1: DW k5 (1 map) + PW 1->F + 1x1 shortcut
    p += 6 + 2 * F + 2 * F;         m += (5 + 2 * F) * t * D
    t //= 2                                                  # block 2: DW k5 (F maps) + PW F->2F + 1x1 shortcut
    p += 6 * F + 2 * (2 * F * F + 2 * F); m += (5 * F + 4 * F * F) * t * D
    t //= 2
    c = 2 * F                                                # unstrided blocks, identity shortcut
    p += blocks * (6 * c + c * c + c);  m += blocks * (5 * c + c * c) * t * D
    fin = c * D
    p += 2 * 3 * (fin * H + H * H + 2 * H);  m += 2 * 3 * (fin * H + H * H) * t
    g = 2 * H
    p += g + 1;                     m += g * t              # attention scores
    p += g * C + C;                 m += g * C              # classifier
    return Cost(p, m)


def tiny_har(T: int, D: int, C: int, F: int = 32) -> Cost:
    """TinyHAR with HARena's defaults: four valid (k x 1) convs (k 5, 5, 3, 3; stride 2, 1, 2, 1) on each channel,
    self-attention across channels at every step (projections and both attention products counted), FC channel
    fusion D*F -> 2F, a GRU (2F units), FC temporal fusion of all steps, classifier."""
    p = m = 0
    t = T
    for i, (k, s) in enumerate([(5, 2), (5, 1), (3, 2), (3, 1)]):
        t = (t - k) // s + 1
        c_in = 1 if i == 0 else F
        p += k * c_in * F + F;          m += k * c_in * F * t * D
    p += 3 * F * F + 1;                 m += (3 * D * F * F + 2 * D * D * F) * t  # attention over channels, per step
    p += D * F * 2 * F + 2 * F;         m += D * F * 2 * F * t                    # channel fusion
    h = 2 * F
    p += 3 * (2 * h * h) + 6 * h;       m += 3 * (2 * h * h) * t                  # GRU, input size = hidden size
    p += t * h * h + h;                 m += t * h * h                            # temporal fusion
    p += h * C + C;                     m += h * C                                # classifier
    return Cost(p, m)


def mlp_har(T: int, D: int, C: int, F: int = 6, S: int = 16, layers: int = 2) -> Cost:
    """MLP-HAR with HARena's defaults: segments of S steps at 50 % overlap; per segment and channel a time and an FFT
    projection to F features (separate weights per channel; the FFT counted as the DFT matmul it is deployed as,
    2 S^2 per segment), fusion 2F -> 2F, then mixer layers (MLP over segments x features per channel, MLP over
    channels x features per segment, expansion 1), temporal merge, classifier. LayerNorm parameters are counted."""
    step = S - S // 2
    n = len(range(0, T - S + 1, step)) + (0 if (T - S) % step == 0 else 1)
    p = m = 0
    p += D * (S * F + F) + D * (2 * S * F + F);  m += D * n * (S * F + 2 * S * F + 2 * S * S)
    p += 2 * 2 * F * n                                                           # LayerNorm, both branches
    e = 2 * F
    p += 2 * F * e + e;                 m += D * n * 2 * F * e                    # fusion
    for _ in range(layers):
        tok, ch = e * n, e * D
        p += 2 * 2 * tok + 2 * (tok * tok + tok);  m += D * 2 * tok * tok        # token mixer (two LayerNorms)
        p += 2 * (ch * ch + ch);                   m += n * 2 * ch * ch          # channel mixer
    p += e * n * e + e + 2 * e;         m += D * e * n * e                        # temporal merge and LayerNorm
    p += e * D * C + C;                 m += e * D * C                            # classifier
    return Cost(p, m)


def cnn_har(T: int, D: int, C: int) -> Cost:
    """CNN-HAR: 50/40/20-map valid convs, overlapping max pools, 400-map fusion at every time step."""
    p = m = 0
    t = T - 4;                  p += 5 * 50 + 50;       m += 5 * 50 * t * D
    t = (t - 4) // 2 + 1 - 4;   p += 50 * 40 * 5 + 40;  m += 50 * 40 * 5 * t * D
    t = (t - 4) // 2 + 1 - 2;   p += 40 * 20 * 3 + 20;  m += 40 * 20 * 3 * t * D
    p += 20 * D * 400 + 400;                            m += 20 * D * 400 * t
    p += 400 * C + C;                                   m += 400 * C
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
    ap.add_argument("--width", type=int, default=NanoHARConfig.width)
    ap.add_argument("--n-mix", type=int, default=NanoHARConfig.n_mix)
    ap.add_argument("--virtual-sensors", type=int, default=NanoHARConfig.virtual_sensors, help="0: automatic")
    ap.add_argument("--n-strides", type=int, default=NanoHARConfig.n_strides, help="0: automatic")
    ap.add_argument("--stem-width", type=int, default=NanoHARConfig.stem_width)
    ap.add_argument("--no-residual", action="store_true")
    args = ap.parse_args()
    cfg = NanoHARConfig(width=args.width, stem_width=args.stem_width, n_mix=args.n_mix,
                        virtual_sensors=args.virtual_sensors, n_strides=args.n_strides,
                        residual=not args.no_residual)
    shapes = BENCHMARK_SHAPES
    if args.T and args.D and args.C:
        shapes = [(f"{args.D} ch, {args.T} steps", args.T, args.D, args.C)]
    print(table(shapes, cfg))


if __name__ == "__main__":
    main()
