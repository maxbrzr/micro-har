"""Generate the operator list that the CMSIS-NN benchmark firmware (mcu/bench) times on the board.

Every model is written as the int8 TFLite operators it would export to (BatchNorm folded, ReLU fused), with the
shapes of one dataset, in NHWC: H = time, W = sensor axes, C = maps. The firmware times each operator with
random data and prints cycles, so per-operator latency can be compared between models and kernel choices.

    uv run python mcu/gen_ops.py --set grid     # kernel grid for the latency model -> mcu/bench/src/ops_gen.h
    uv run python mcu/gen_ops.py --set models   # the model operator lists of docs/notes/findings.md section 8
    uv run python mcu/gen_ops.py --set micro    # MicroHAR on all 16 datasets, deployment and direct layout
    uv run python mcu/gen_ops.py --set baselines  # FC grid, LITEWAY-Light, and CNN-HAR on all 16 datasets
    uv run python mcu/gen_ops.py --set full     # MicroHAR with full mixing convolutions (paper's MicroHAR), all 16
    uv run python mcu/gen_ops.py --set stemgrid # Stem-1-shaped depthwise layers (multiplier, kernel along time)
    uv run python mcu/gen_ops.py --set micro baselines --datasets wear sad hhar  # only new dataset shapes
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from micro_har.benchmark import DATASETS, EXTRA_DATASETS
from micro_har.config import NanoHARConfig
from micro_har.model_king import NanoHARv16Config, widen

OUT = Path(__file__).parent / "bench" / "src" / "ops_gen.h"
BENCH_DATASETS = ["wisdm", "uci_har", "hugadb", "pamap2"]
CAPPED = {"mhealth", "hugadb", "uma_fall", "up_fall", "dsads", "pamap2"}


@dataclass
class Op:
    model: str
    dataset: str
    name: str
    kind: str                 # CONV DW FC ADD MAXPOOL AVGPOOL REDUCEMAX TRANSPOSE SOFTMAX MUL LEAKYRELU LUT
    h: int = 1                # input height (time), width (axes), channels
    w: int = 1
    c: int = 1
    kh: int = 1               # kernel, stride (time only), padding
    kw: int = 1
    s: int = 1
    ph: int = 0
    pw: int = 0
    oc: int = 1               # CONV output channels
    mult: int = 1             # DW channel multiplier
    rows: int = 1             # FC batches / SOFTMAX rows
    n_in: int = 1             # FC input features / SOFTMAX row size
    n_out: int = 1            # FC outputs
    elems: int = 1            # ADD / MUL / TRANSPOSE element count
    macs: int = 0
    group: str = field(default="")  # which part of the model (for the analysis)

    def out_hw(self) -> tuple[int, int]:
        return (self.h + 2 * self.ph - self.kh) // self.s + 1, self.w + 2 * self.pw - self.kw + 1


def conv(model, ds, name, group, h, w, c, oc, kh, kw=1, s=1, ph=None, pw=0):
    ph = kh // 2 if ph is None else ph
    op = Op(model, ds, name, "CONV", h, w, c, kh, kw, s, ph, pw, oc=oc, group=group)
    oh, ow = op.out_hw()
    op.macs = oh * ow * oc * kh * kw * c
    return op, oh, ow


def dw(model, ds, name, group, h, w, c, kh, kw=1, s=1, mult=1, ph=None, pw=0):
    ph = kh // 2 if ph is None else ph
    op = Op(model, ds, name, "DW", h, w, c, kh, kw, s, ph, pw, mult=mult, group=group)
    oh, ow = op.out_hw()
    op.macs = oh * ow * c * mult * kh * kw
    return op, oh, ow


def fc(model, ds, name, group, rows, n_in, n_out):
    return Op(model, ds, name, "FC", rows=rows, n_in=n_in, n_out=n_out, macs=rows * n_in * n_out, group=group)


def nano_har(ds, cfg: NanoHARConfig, model="nanohar", fold=False):
    """fold=True: the same network exported with the sensor axes folded into channels for every depthwise conv
    ((t, D, c) and (t, 1, D*c) are the same NHWC memory, so this is a free reshape; the depthwise weights are tiled
    D times). Stem 1 then is a depthwise conv with channel multiplier c1 over the D axes, and both pools are
    MAX_POOL_2D instead of REDUCE_MAX."""
    T, D, K = ds.T, ds.C, ds.K
    cfg = cfg.resolve(T, D)
    c1, c2, k, r = cfg.stem_width, cfg.width, cfg.kernel, cfg.virtual_sensors
    ops = []
    if fold:
        a, t1, _ = dw(model, ds.id, f"stem1 dw k5 /2 mult{c1} folded", "per-axis", T, 1, D, k, s=2, mult=c1)
    else:
        a, t1, _ = conv(model, ds.id, "stem1 conv k5 /2", "per-axis", T, D, 1, c1, k, s=2)
    if fold:  # 1 -> c1 maps per axis is a depthwise 1x1 conv with multiplier c1 over the D axes
        b, _, _ = dw(model, ds.id, f"stem1 shortcut dw 1x1 /2 mult{c1} folded", "shortcuts", T, 1, D, 1, s=2, mult=c1, ph=0)
    else:
        b, _, _ = conv(model, ds.id, "stem1 shortcut 1x1 /2", "shortcuts", T, D, 1, c1, 1, s=2, ph=0)
    ops += [a, b, Op(model, ds.id, "stem1 add", "ADD", elems=t1 * D * c1, group="shortcuts")]
    a, t2, _ = dw(model, ds.id, "stem2 dw k5 /2", "per-axis", t1, *((1, D * c1) if fold else (D, c1)), k, s=2)
    b, _, _ = conv(model, ds.id, "stem2 pw 1x1", "per-axis", t2, D, c1, c2, 1, ph=0)
    sc, _, _ = conv(model, ds.id, "stem2 shortcut 1x1 /2", "shortcuts", t1, D, c1, c2, 1, s=2, ph=0)
    ops += [a, b, sc, Op(model, ds.id, "stem2 add", "ADD", elems=t2 * D * c2, group="shortcuts")]
    t = t2
    for i in range(cfg.fine_blocks):
        a, t, _ = dw(model, ds.id, f"fine{i} dw k5", "per-axis", t, *((1, D * c2) if fold else (D, c2)), k)
        ops += [a, Op(model, ds.id, f"fine{i} add", "ADD", elems=t * D * c2, group="per-axis")]
    for i in range(cfg.n_strides - 2):
        a, t, _ = dw(model, ds.id, f"strided{i} dw k5 /2", "per-axis", t, *((1, D * c2) if fold else (D, c2)), k, s=2)
        b, _, _ = conv(model, ds.id, f"strided{i} pw 1x1", "per-axis", t, D, c2, c2, 1, ph=0)
        ops += [a, b]
    t_short = t
    for i in range(cfg.n_mix - 1):
        a, t, _ = dw(model, ds.id, f"extra{i} dw k5", "per-axis", t, *((1, D * c2) if fold else (D, c2)), k)
        b, _, _ = conv(model, ds.id, f"extra{i} pw 1x1", "per-axis", t, D, c2, c2, 1, ph=0)
        ops += [a, b]
    for view, tv in (("short", t_short), ("long", t)):
        a, _, _ = dw(model, ds.id, f"fusion {view} dw 1xD mult{r}", "fusion", tv, D, c2, 1, kw=D, mult=r, ph=0)
        ops.append(a)
        if fold:
            ops.append(Op(model, ds.id, f"pool {view} maxpool", "MAXPOOL", tv, 1, c2 * r, kh=tv, group="pool"))
        else:
            ops.append(Op(model, ds.id, f"pool {view} reduce_max", "REDUCEMAX", tv, 1, c2 * r, group="pool"))
    ops.append(fc(model, ds.id, "classifier", "head", 1, 2 * c2 * r, K))
    return ops


def king(ds, model="king"):
    T, D, K = ds.T, ds.C, ds.K
    cfg = NanoHARv16Config().resolve(T, D)
    c = cfg.width
    few = D < cfg.fc_stem_min_axes
    ops = []
    if few:
        k = cfg.few_axis_kernel
        maps = widen(cfg.few_axis_maps, cfg.axis_width, cfg.few_axis_layers)
        t, cin = T, 1
        for i, m in enumerate(maps):
            a, t, _ = conv(model, ds.id, f"stem{i} conv k{k} /2", "per-axis", t, D, cin, m, k, s=2)
            ops.append(a)
            cin = m
        halvings = cfg.few_axis_layers
    else:
        k = cfg.kernel
        maps = widen(cfg.axis_maps, cfg.axis_width, cfg.axis_layers)
        p = cfg.stem_patch
        t = T // p
        ops.append(fc(model, ds.id, f"patch fc {p}->{maps[0]}", "per-axis", D * t, p, maps[0]))
        for a_, b_ in zip(maps, maps[1:]):
            t //= 2
            ops.append(fc(model, ds.id, f"pair fc {2 * a_}->{b_}", "per-axis", D * t, 2 * a_, b_))
        ops.append(Op(model, ds.id, "transpose axis-major -> time-major", "TRANSPOSE", D, t, maps[-1],
                      elems=D * t * maps[-1], group="per-axis"))
        halvings = (p.bit_length() - 1) + cfg.axis_layers - 1
    stride = 2 if cfg.n_strides > halvings else 1
    if not few and D < cfg.fusion_fc_max_axes:
        tf = (t + stride - 1) // stride
        ops.append(fc(model, ds.id, f"fusion fc {D * maps[-1]}->{c}", "fusion", tf, D * maps[-1], c))
        t = tf
    else:
        a, t, _ = conv(model, ds.id, f"fusion conv 1xD {maps[-1]}->{c}", "fusion", t, D, maps[-1], c, 1, kw=D, s=stride,
                       ph=0)
        ops.append(a)
    ops.append(Op(model, ds.id, "pool short maxpool", "MAXPOOL", t, 1, c, kh=t, group="pool"))
    a, _, _ = dw(model, ds.id, f"extra dw k{k}", "tail", t, 1, c, k)
    b, _, _ = conv(model, ds.id, "extra pw 1x1", "tail", t, 1, c, c, 1, ph=0)
    ops += [a, b, Op(model, ds.id, "extra add", "ADD", elems=t * c, group="tail")]
    a, _, _ = conv(model, ds.id, "attention 1x1", "tail", t, 1, c, 1, 1, ph=0)
    ops += [a, Op(model, ds.id, "attention softmax", "SOFTMAX", rows=1, n_in=t, group="tail"),
            Op(model, ds.id, "attention mul", "MUL", elems=t * c, group="tail"),
            Op(model, ds.id, "pool attention avgpool", "AVGPOOL", t, 1, c, kh=t, group="pool"),
            Op(model, ds.id, "pool long maxpool", "MAXPOOL", t, 1, c, kh=t, group="pool"),
            fc(model, ds.id, "classifier", "head", 1, 3 * c, K)]
    return ops


def liteway(ds, model="liteway", fold=False):
    """LITEWAY-Light (released defaults F=4, H=16) as int8 TFLite operators. LeakyReLU cannot be fused into the
    conv, so it is its own operator (TFLite Micro reference); GELU and ELU run as int8 lookup tables. fold=True: every
    depthwise conv on the (t, 1, D*c) view, as for nanohar_fold."""
    T, D, K = ds.T, ds.C, ds.K
    F, H = 4, 16
    v = (lambda c: (1, D * c)) if fold else (lambda c: (D, c))
    ops = []
    t = T
    for i, (cin, cout) in enumerate(((1, F), (F, 2 * F))):
        a, tn, _ = dw(model, ds.id, f"stem{i + 1} dw k5 /2", "per-axis", t, *v(cin), 5, s=2)
        if fold and cin == 1:
            b, _, _ = dw(model, ds.id, f"stem{i + 1} pw 1x1 mult{cout} folded", "per-axis", tn, 1, D, 1, mult=cout, ph=0)
            sc, _, _ = dw(model, ds.id, f"stem{i + 1} shortcut dw 1x1 /2 mult{cout} folded", "shortcuts", t, 1, D, 1,
                          s=2, mult=cout, ph=0)
        else:
            b, _, _ = conv(model, ds.id, f"stem{i + 1} pw 1x1", "per-axis", tn, D, cin, cout, 1, ph=0)
            sc, _, _ = conv(model, ds.id, f"stem{i + 1} shortcut 1x1 /2", "shortcuts", t, D, cin, cout, 1, s=2, ph=0)
        n = tn * D * cout
        ops += [a, b, Op(model, ds.id, f"stem{i + 1} leaky_relu", "LEAKYRELU", elems=n, group="activations"),
                sc, Op(model, ds.id, f"stem{i + 1} add", "ADD", elems=n, group="shortcuts")]
        t = tn
    for i in range(4):
        a, t, _ = dw(model, ds.id, f"block{i} dw k5", "per-axis", t, *v(2 * F), 5)
        ops.append(a)
    fin = 2 * F * D
    ops.append(Op(model, ds.id, "transpose (axes x maps) -> (maps x axes)", "TRANSPOSE", D, 2 * F, 1, rows=t,
                  elems=t * fin, group="fusion"))
    a, _, _ = dw(model, ds.id, "sctm dw k5", "fusion", t, 1, fin, 5)
    b, _, _ = conv(model, ds.id, f"sctm pw {fin}->{H} (on h)", "fusion", t, 1, fin, H, 1, ph=0)
    c, _, _ = conv(model, ds.id, f"sctm pw {fin}->{H} (on x)", "fusion", t, 1, fin, H, 1, ph=0)
    ops += [a, Op(model, ds.id, "sctm gelu", "LUT", elems=t * fin, group="activations"), b, c,
            Op(model, ds.id, "sctm elu", "LUT", elems=t * H, group="activations")]
    g = 2 * H
    a, _, _ = conv(model, ds.id, "attention 1x1", "tail", t, 1, g, 1, 1, ph=0)
    ops += [a, Op(model, ds.id, "attention softmax", "SOFTMAX", rows=1, n_in=t, group="tail"),
            Op(model, ds.id, "attention mul", "MUL", elems=t * g, group="tail"),
            Op(model, ds.id, "pool attention avgpool", "AVGPOOL", t, 1, g, kh=t, group="pool"),
            fc(model, ds.id, "classifier", "head", 1, g, K)]
    return ops


def kernel_probes(ds):
    """The fusion conv of NanoHAR with other channel multipliers, and max pool instead of reduce max."""
    D, t, c2 = ds.C, 19, 8
    ops = []
    for r in (2, 3, 4, 6, 8):
        a, _, _ = dw("probe", ds.id, f"fusion dw 1xD mult{r}", "fusion", t, D, c2, 1, kw=D, mult=r, ph=0)
        ops.append(a)
    for r in (2, 4, 6):
        ops.append(Op("probe", ds.id, f"reduce_max 19x{c2 * r}", "REDUCEMAX", t, 1, c2 * r, group="pool"))
        ops.append(Op("probe", ds.id, f"maxpool 19x{c2 * r}", "MAXPOOL", t, 1, c2 * r, kh=t, group="pool"))
    return ops


def fits(o: Op, big: bool = False) -> bool:
    """Whether the firmware's buffers hold the operator (in/out/weights 64 KB, second input 32 KB).

    The buffers grew to 96 KB on 2026-11-17 for CNN-HAR (`big=True`); the grid and model sets keep the 64 KB limit
    so that they stay the operator lists that were measured."""
    lim = 98304 if big else 65536
    if o.kind in ("CONV", "DW"):
        oh, ow = o.out_hw()
        oc = o.oc if o.kind == "CONV" else o.c * o.mult
        w = o.kh * o.kw * (o.c * o.oc if o.kind == "CONV" else oc)
        return o.h * o.w * o.c <= lim and oh * ow * oc <= lim and w <= lim and oc <= 512 and oh >= 1 and ow >= 1
    if o.kind == "FC":
        return o.rows * o.n_in <= lim and o.rows * o.n_out <= lim and o.n_in * o.n_out <= lim
    if o.kind in ("ADD", "MUL"):
        return o.elems <= 32768
    return o.h * o.w * o.c <= lim and o.elems <= lim


def grid() -> list[Op]:
    """Kernel grid for fitting the latency model: each kernel type over channels, kernel, stride, and pixels."""
    ops = []
    g = "grid"
    for c in (1, 4, 8, 16, 32, 64, 128, 416):
        for k in (1, 3, 5, 7):
            for s in (1, 2):
                for h, w in ((76, 1), (38, 9), (150, 3)):
                    if k == 1 and s == 1 and c > 16:
                        continue
                    op, _, _ = dw(g, "grid", f"dw c{c} k{k} s{s} {h}x{w}", g, h, w, c, k, s=s)
                    ops.append(op)
    for c in (3, 8, 12):
        for r in (2, 3, 4, 6, 8):
            for w in (3, 9, 38, 52):
                op, _, _ = dw(g, "grid", f"dw mult{r} c{c} 1x{w}", g, 19, w, c, 1, kw=w, mult=r, ph=0)
                ops.append(op)
        for r in (2, 4, 8):
            op, _, _ = dw(g, "grid", f"dw mult{r} c{c} k5 s2", g, 150, 1, c, 5, s=2, mult=r)
            ops.append(op)
    for cin in (1, 4, 8, 12, 16, 32):
        for cout in (4, 8, 16, 32, 48):
            for k in (3, 5, 7):
                for s in (1, 2):
                    for h, w in ((76, 1), (38, 9)):
                        op, _, _ = conv(g, "grid", f"conv {cin}->{cout} k{k} s{s} {h}x{w}", g, h, w, cin, cout, k, s=s)
                        ops.append(op)
    for cin in (1, 4, 8, 16, 32, 64, 416):
        for cout in (1, 4, 8, 16, 32, 48):
            for s in (1, 2):
                for h, w in ((38, 1), (38, 9), (76, 9)):
                    op, _, _ = conv(g, "grid", f"conv1x1 {cin}->{cout} s{s} {h}x{w}", g, h, w, cin, cout, 1, s=s, ph=0)
                    ops.append(op)
    for cin in (4, 12):
        for cout in (16, 48):
            for w in (9, 52):
                for s in (1, 2):
                    op, _, _ = conv(g, "grid", f"conv 1x{w} {cin}->{cout} s{s}", g, 38, w, cin, cout, 1, kw=w, s=s, ph=0)
                    ops.append(op)
    for rows in (1, 18, 162, 1000):
        for n_in in (4, 16, 64, 108, 456):
            for n_out in (6, 8, 12, 32, 48):
                ops.append(fc(g, "grid", f"fc rows{rows} {n_in}->{n_out}", g, rows, n_in, n_out))
    for n in (256, 2048, 16384):
        for kind in ("ADD", "MUL", "LEAKYRELU", "LUT"):
            ops.append(Op(g, "grid", f"{kind.lower()} {n}", kind, elems=n, group=g))
        ops.append(Op(g, "grid", f"transpose {n}", "TRANSPOSE", 8, n // 64, 8, elems=n, group=g))
    for h in (8, 19, 38, 76):
        for c in (8, 32, 64, 256):
            for kind in ("MAXPOOL", "AVGPOOL", "REDUCEMAX"):
                ops.append(Op(g, "grid", f"{kind.lower()} {h}x{c}", kind, h, 1, c, kh=h, group=g))
        ops.append(Op(g, "grid", f"softmax {h}", "SOFTMAX", rows=1, n_in=h, group=g))
    return [o for o in ops if fits(o)]


def models() -> list[Op]:
    """Every model operator list measured so far (sections 8 and 8.1 of docs/notes/findings.md)."""
    by_id = {d.id: d for d in DATASETS + EXTRA_DATASETS}  # the kernel benchmark set predates the 2026-11-19 swap
    ops: list[Op] = []
    for i in BENCH_DATASETS:
        ds = by_id[i]
        cfg = NanoHARConfig(max_fused=48 if i in CAPPED else 120)
        ops += nano_har(ds, cfg) + king(ds) + kernel_probes(ds) + nano_har(ds, cfg, "nanohar_fold", fold=True)
        ops += liteway(ds) + liteway(ds, "liteway_fold", fold=True)
    return ops


def micro_har(ds, model="microhar", fold=True) -> list[Op]:
    """MicroHAR exactly as the latency model lists it (micro_har.latency.micro_har_ops), so measured and estimated
    latency compare operator by operator. MicroHAR was not used to fit the latency model."""
    from dataclasses import asdict

    from micro_har import latency
    return [Op(model, ds.id, **asdict(o)) for o in latency.micro_har_ops(ds.T, ds.C, ds.K, fold=fold)]


def from_latency(model: str, ds, ops) -> list[Op]:
    from dataclasses import asdict
    return [Op(model, ds.id, **asdict(o)) for o in ops]


def baselines() -> list[Op]:
    """Re-measurement of the fully connected grid (firmware fix of findings 8.3), LITEWAY-Light in both layouts and
    CNN-HAR on every paper dataset, all as the latency model lists them. CNN-HAR operators that do not fit the
    96 KB buffers are left out (and are too large for the board's RAM in practice)."""
    from micro_har import latency
    ops = [o for o in grid() if o.kind == "FC"]
    for ds in DATASETS:
        ops += from_latency("lwlight_fold", ds, latency.liteway_ops(ds.T, ds.C, ds.K, fold=True))
        ops += from_latency("lwlight", ds, latency.liteway_ops(ds.T, ds.C, ds.K, fold=False))
        ops += [o for o in from_latency("cnnhar", ds, latency.cnn_har_ops(ds.T, ds.C, ds.K)) if fits(o, big=True)]
    return [o for o in ops if fits(o, big=True)]


def micro() -> list[Op]:
    """MicroHAR on every paper dataset, in the deployment layout (folded) and the direct export (paper 7.5)."""
    ops: list[Op] = []
    for ds in DATASETS:
        ops += micro_har(ds) + micro_har(ds, "microhar_unfold", fold=False)
    return ops


def stemgrid() -> list[Op]:
    """Grid extension for depthwise convolutions with a channel multiplier and a kernel along time on one input map
    per channel, the shape of MicroHAR's Stem 1, which the original grid covers only at 150 steps (findings 14.16)."""
    ops = []
    g = "stemgrid"
    for mult in (4, 8):
        for k in ((3, 5) if mult == 4 else (5,)):
            for s in ((1, 2) if mult == 4 else (2,)):
                for h in (60, 150, 300, 600):
                    for c in (3, 6, 12, 24, 48):
                        op, _, _ = dw(g, "grid", f"dw mult{mult} c{c} k{k} s{s} h{h}", g, h, 1, c, k, s=s, mult=mult)
                        ops.append(op)
    return [o for o in ops if fits(o)]


def full() -> list[Op]:
    """MicroHAR with full mixing convolutions (the paper's MicroHAR since findings 14.14; the ReLU after Stem 1 is fused
    and adds no operator) as the latency model lists it, on every paper dataset, plus the separable MicroHAR on three
    datasets as a control for drift against the earlier micro run."""
    from micro_har import latency
    ops: list[Op] = []
    for ds in DATASETS:
        ops += [o for o in from_latency("microhar_full", ds, latency.micro_har_ops(ds.T, ds.C, ds.K, full_mix=True))
                if fits(o, big=True)]
    ops += [o for ds in DATASETS if ds.id in ("wisdm", "uci_har", "pamap2") for o in micro_har(ds, "microhar_ctrl")]
    return ops


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", choices=["models", "grid", "micro", "baselines", "full", "stemgrid"], default=["grid"])
    ap.add_argument("--datasets", nargs="+", help="keep only these datasets' operators (drops the grid)")
    args = ap.parse_args()
    sets = {"grid": grid, "models": models, "micro": micro, "baselines": baselines, "full": full, "stemgrid": stemgrid}
    ops = [o for name in args.set for o in sets[name]()]
    if args.datasets:
        ops = [o for o in ops if o.dataset in args.datasets]
    lines = ["/* generated by mcu/gen_ops.py, do not edit */", "#pragma once", '#include "ops.h"',
             "static const op_t OPS[] = {"]
    for o in ops:
        lines.append(
            f'    {{"{o.model}", "{o.dataset}", "{o.name}", "{o.group}", OP_{o.kind}, {o.h}, {o.w}, {o.c}, {o.kh}, '
            f"{o.kw}, {o.s}, {o.ph}, {o.pw}, {o.oc}, {o.mult}, {o.rows}, {o.n_in}, {o.n_out}, {o.elems}, {o.macs}}},")
    lines += ["};", f"#define N_OPS {len(ops)}", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"{len(ops)} operators -> {OUT}")


if __name__ == "__main__":
    main()
