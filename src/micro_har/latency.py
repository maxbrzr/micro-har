"""Estimated inference latency on a Cortex-M33 with CMSIS-NN (nRF5340 application core, 128 MHz).

A model is written as the int8 TFLite operators it exports to (BatchNorm folded, ReLU fused, NHWC with H = time,
W = sensor axes, C = maps). Each operator's cycles come from a per-kernel model fitted to on-device measurements:

    cycles = fixed + a * output pixels + b * output elements + c * MACs     (per kernel type, see COEFFS)

The kernel type matters more than the MAC count on this target: depthwise convs cost about 18-22 cycles per MAC,
regular and 1x1 convs about 2, and every output pixel and element carries a fixed cost. Measurements, the kernel
grid, and the validation are in docs/notes/findings.md (section 8) and mcu/ (firmware and raw data).

The estimate covers the kernels only: no TFLite Micro interpreter overhead per operator, weights in RAM.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .config import NanoHARConfig, micro_har_config

CLOCK_MHZ = 128


@dataclass
class Op:
    kind: str                 # CONV DW FC ADD MUL MAXPOOL AVGPOOL REDUCEMAX TRANSPOSE SOFTMAX LEAKYRELU LUT
    name: str = ""
    group: str = ""           # part of the model, for breakdowns
    h: int = 1                # input height (time), width (sensor axes), channels
    w: int = 1
    c: int = 1
    kh: int = 1               # kernel, stride along time, padding
    kw: int = 1
    s: int = 1
    ph: int = 0
    pw: int = 0
    oc: int = 1               # CONV output channels
    mult: int = 1             # DW channel multiplier
    rows: int = 1             # FC batches, SOFTMAX rows, TRANSPOSE repetitions
    n_in: int = 1             # FC inputs, SOFTMAX row size
    n_out: int = 1            # FC outputs
    elems: int = 1            # ADD, MUL, LEAKYRELU, LUT, TRANSPOSE element count
    macs: int = 0

    def out_hw(self) -> tuple[int, int]:
        return (self.h + 2 * self.ph - self.kh) // self.s + 1, self.w + 2 * self.pw - self.kw + 1

    def pool_rows(self) -> int:
        """Output rows of MAXPOOL / AVGPOOL: stride s if s > 1, else non-overlapping windows of kh steps."""
        return (self.h - self.kh) // (self.s if self.s > 1 else self.kh) + 1

    def features(self) -> tuple[int, int, int]:
        """(output pixels, output elements, MACs); pooling counts input elements, the data it reads."""
        if self.kind in ("CONV", "DW"):
            oh, ow = self.out_hw()
            return oh * ow, oh * ow * (self.oc if self.kind == "CONV" else self.c * self.mult), self.macs
        if self.kind == "FC":
            return self.rows, self.rows * self.n_out, self.macs
        if self.kind in ("MAXPOOL", "AVGPOOL"):
            # windows of kh steps with stride s (s = 1 means kh, so a global pool has one output row)
            oh = self.pool_rows()
            return oh, oh * self.kh * self.w * self.c, 0
        if self.kind == "REDUCEMAX":
            return 1, self.h * self.w * self.c, 0
        if self.kind == "SOFTMAX":
            return self.rows, self.rows * self.n_in, 0
        return 1, self.elems, 0

    def kernel(self) -> str:
        """The CMSIS-NN kernel family the operator dispatches to (what the coefficients are fitted per)."""
        if self.kind == "DW":
            if self.mult % 4 == 0 and self.kw == 1 and self.kh > 1:
                # Kernel along time only (Stem 1): CMSIS-NN loops over kernel rows outside and columns inside, so
                # every tap pays the outer-loop overhead; fitted on its own grid (findings 14.16).
                return "DW mult4k time"
            return "DW mult1" if self.mult == 1 else ("DW mult4k" if self.mult % 4 == 0 else "DW multX")
        if self.kind == "CONV":
            if self.kh * self.kw == 1:
                return "CONV 1x1" if self.s == 1 else "CONV 1x1 strided"
            return "CONV"
        return self.kind


def conv(name, group, h, w, c, oc, kh, kw=1, s=1, ph=None, pw=0) -> tuple[Op, int, int]:
    op = Op("CONV", name, group, h, w, c, kh, kw, s, kh // 2 if ph is None else ph, pw, oc=oc)
    oh, ow = op.out_hw()
    op.macs = oh * ow * oc * kh * kw * c
    return op, oh, ow


def dw(name, group, h, w, c, kh, kw=1, s=1, mult=1, ph=None, pw=0) -> tuple[Op, int, int]:
    op = Op("DW", name, group, h, w, c, kh, kw, s, kh // 2 if ph is None else ph, pw, mult=mult)
    oh, ow = op.out_hw()
    op.macs = oh * ow * c * mult * kh * kw
    return op, oh, ow


def fc(name, group, rows, n_in, n_out) -> Op:
    return Op("FC", name, group, rows=rows, n_in=n_in, n_out=n_out, macs=rows * n_in * n_out)


UNSUPPORTED = ("attention_pool", "mean_pool", "separable_fusion", "map_mixing", "dilate", "sensor_dropout",
               "input_proj")


def nano_har_ops(T: int, D: int, K: int, config: NanoHARConfig | None = None, *, fold: bool = True,
                 **overrides) -> list[Op]:
    """NanoHAR as int8 TFLite operators for a T x D window and K classes.

    fold=True is the deployment layout: every depthwise conv runs on the (t, 1, D*c) view of the same memory
    (weights tiled D times, identical outputs), stem 1 and its shortcut are depthwise convs with multiplier c1 over
    the D axes, and pooling uses MAX_POOL_2D. fold=False is the direct export (REDUCE_MAX pooling).
    Training-only options (dropout) do not change the operators; relu_mid and stem1_linear only move or drop a
    fused activation. stem_act="leaky" adds a LeakyReLU operator after each stem (it cannot be fused).
    """
    cfg = replace(config or NanoHARConfig(), **overrides).resolve(T, D)
    for name in UNSUPPORTED:
        default = getattr(NanoHARConfig(), name)
        if getattr(cfg, name) != default:
            raise NotImplementedError(f"{name} has no operator mapping in the latency model")
    c1, c2, k, r = cfg.stem_width, cfg.width, cfg.kernel, cfg.virtual_sensors
    view = (lambda c: (1, D * c)) if fold else (lambda c: (D, c))
    ops: list[Op] = []

    if fold:
        a, t1, _ = dw(f"stem1 dw k{k} /2 mult{c1}", "stems", T, 1, D, k, s=2, mult=c1)
    else:
        a, t1, _ = conv(f"stem1 conv k{k} /2", "stems", T, D, 1, c1, k, s=2)
    ops.append(a)
    if cfg.stem_act == "leaky" and not cfg.stem1_linear:  # LeakyReLU cannot be fused into the conv
        ops.append(Op("LEAKYRELU", "stem1 leaky_relu", "stems", elems=t1 * D * c1))
    if cfg.stem_shortcut(1):
        if fold:  # 1 -> c1 maps per axis: a depthwise 1x1 conv with multiplier c1
            b, _, _ = dw(f"stem1 shortcut 1x1 /2 mult{c1}", "shortcuts", T, 1, D, 1, s=2, mult=c1, ph=0)
        else:
            b, _, _ = conv("stem1 shortcut 1x1 /2", "shortcuts", T, D, 1, c1, 1, s=2, ph=0)
        ops += [b, Op("ADD", "stem1 add", "shortcuts", elems=t1 * D * c1)]
    a, t2, _ = dw(f"stem2 dw k{k} /2", "stems", t1, *view(c1), k, s=2)
    b, _, _ = conv("stem2 pw 1x1", "stems", t2, D, c1, c2, 1, ph=0)
    ops += [a, b]
    if cfg.stem_act == "leaky":
        ops.append(Op("LEAKYRELU", "stem2 leaky_relu", "stems", elems=t2 * D * c2))
    if cfg.stem_shortcut(2):
        sc, _, _ = conv("stem2 shortcut 1x1 /2", "shortcuts", t1, D, c1, c2, 1, s=2, ph=0)
        ops += [sc, Op("ADD", "stem2 add", "shortcuts", elems=t2 * D * c2)]
    t = t2
    t_short = t if cfg.early_short else None
    for i in range(cfg.fine_blocks):
        a, t, _ = dw(f"fine{i} dw k{k}", "blocks", t, *view(c2), k)
        ops.append(a)
        if cfg.fine_mix:
            b, _, _ = conv(f"fine{i} pw 1x1", "blocks", t, D, c2, c2, 1, ph=0)
            ops.append(b)
        ops.append(Op("ADD", f"fine{i} add", "blocks", elems=t * D * c2))
    for i in range(cfg.n_strides - 2):
        if cfg.full_mix:
            a, t, _ = conv(f"strided{i} conv k{k} /2", "blocks", t, D, c2, c2, k, s=2)
            ops.append(a)
            continue
        a, t, _ = dw(f"strided{i} dw k{k} /2", "blocks", t, *view(c2), k, s=2)
        b, _, _ = conv(f"strided{i} pw 1x1", "blocks", t, D, c2, c2, 1, ph=0)
        ops += [a, b]
    for i in range(cfg.n_mix - 1):
        if cfg.multi_scale and t_short is None and i == cfg.short_after:
            t_short = t
        if cfg.full_mix:
            a, t, _ = conv(f"extra{i} conv k{k}", "blocks", t, D, c2, c2, k)
            ops.append(a)
        else:
            a, t, _ = dw(f"extra{i} dw k{k}", "blocks", t, *view(c2), k)
            b, _, _ = conv(f"extra{i} pw 1x1", "blocks", t, D, c2, c2, 1, ph=0)
            ops += [a, b]
        if cfg.mix_residual:
            ops.append(Op("ADD", f"extra{i} add", "blocks", elems=t * D * c2))
    views = [("short", t_short), ("long", t)] if cfg.multi_scale else [("", t)]
    for label, tv in views:
        a, _, _ = dw(f"fusion {label} 1xD mult{r}".replace("  ", " "), "fusion", tv, D, c2, 1, kw=D, mult=r, ph=0)
        ops.append(a)
        g = c2 * r
        if label == "long" and cfg.view_pool == "attention":  # score, softmax over time, weighting, sum
            s_op, _, _ = conv("attention score 1x1", "pool", tv, 1, g, 1, 1, ph=0)
            ops += [s_op, Op("SOFTMAX", "attention softmax", "pool", rows=1, n_in=tv),
                    Op("MUL", "attention mul", "pool", elems=tv * g),
                    Op("AVGPOOL", "pool long attention", "pool", tv, 1, g, kh=tv)]
            continue
        mean = cfg.view_pool == "mean" or (label == "long" and cfg.view_pool == "mixed")
        kind = "AVGPOOL" if mean and fold else "MAXPOOL" if fold else "REDUCEMAX"
        ops.append(Op(kind, f"pool {label}".strip(), "pool", tv, 1, g, kh=tv if fold else 1))
    ops.append(fc("classifier", "head", 1, len(views) * c2 * r, K))
    return ops


def liteway_ops(T: int, D: int, K: int, *, fold: bool = True, F: int = 4, H: int = 16) -> list[Op]:
    """LITEWAY-Light (released defaults) as int8 TFLite operators. LeakyReLU after the stems is its own operator
    (it cannot be fused), GELU and ELU are int8 lookup tables, and the (axes, maps) -> (maps, axes) reshape before
    the SCTM is a transpose. fold as for nano_har_ops."""
    view = (lambda c: (1, D * c)) if fold else (lambda c: (D, c))
    ops: list[Op] = []
    t = T
    for i, (cin, cout) in enumerate(((1, F), (F, 2 * F))):
        a, tn, _ = dw(f"stem{i + 1} dw k5 /2", "stems", t, *view(cin), 5, s=2)
        if fold and cin == 1:
            b, _, _ = dw(f"stem{i + 1} pw 1x1 mult{cout}", "stems", tn, 1, D, 1, mult=cout, ph=0)
            sc, _, _ = dw(f"stem{i + 1} shortcut 1x1 /2 mult{cout}", "shortcuts", t, 1, D, 1, s=2, mult=cout, ph=0)
        else:
            b, _, _ = conv(f"stem{i + 1} pw 1x1", "stems", tn, D, cin, cout, 1, ph=0)
            sc, _, _ = conv(f"stem{i + 1} shortcut 1x1 /2", "shortcuts", t, D, cin, cout, 1, s=2, ph=0)
        n = tn * D * cout
        ops += [a, b, Op("LEAKYRELU", f"stem{i + 1} leaky_relu", "activations", elems=n),
                sc, Op("ADD", f"stem{i + 1} add", "shortcuts", elems=n)]
        t = tn
    for i in range(4):
        a, t, _ = dw(f"block{i} dw k5", "blocks", t, *view(2 * F), 5)
        ops.append(a)
    fin = 2 * F * D
    ops.append(Op("TRANSPOSE", "transpose (axes x maps) -> (maps x axes)", "fusion", D, 2 * F, 1, rows=t,
                  elems=t * fin))
    a, _, _ = dw("sctm dw k5", "fusion", t, 1, fin, 5)
    b, _, _ = conv(f"sctm pw {fin}->{H} (on h)", "fusion", t, 1, fin, H, 1, ph=0)
    c, _, _ = conv(f"sctm pw {fin}->{H} (on x)", "fusion", t, 1, fin, H, 1, ph=0)
    ops += [a, Op("LUT", "sctm gelu", "activations", elems=t * fin), b, c,
            Op("LUT", "sctm elu", "activations", elems=t * H)]
    g = 2 * H
    a, _, _ = conv("attention 1x1", "tail", t, 1, g, 1, 1, ph=0)
    ops += [a, Op("SOFTMAX", "attention softmax", "tail", rows=1, n_in=t),
            Op("MUL", "attention mul", "tail", elems=t * g),
            Op("AVGPOOL", "attention pool", "pool", t, 1, g, kh=t),
            fc("classifier", "head", 1, g, K)]
    return ops


def cnn_har_ops(T: int, D: int, K: int) -> list[Op]:
    """CNN-HAR (baselines/cnn_har.py) as int8 TFLite operators: valid 5/5/3-step convolutions with 50/40/20 maps
    and fused ReLU, max pools of 4 steps with stride 2, the 1 x D fusion convolution to 400 maps, a global max, and
    the classifier as a fully connected layer. Local response normalization is left out: CMSIS-NN has no kernel for
    it, so this is a lower bound on CNN-HAR's latency."""
    a, t, _ = conv("conv1 k5", "encoder", T, D, 1, 50, 5, ph=0)
    p1 = Op("MAXPOOL", "pool1 k4 /2", "encoder", t, D, 50, kh=4, s=2)
    t = p1.pool_rows()
    b, t, _ = conv("conv2 k5", "encoder", t, D, 50, 40, 5, ph=0)
    p2 = Op("MAXPOOL", "pool2 k4 /2", "encoder", t, D, 40, kh=4, s=2)
    t = p2.pool_rows()
    c, t, _ = conv("conv3 k3", "encoder", t, D, 40, 20, 3, ph=0)
    f, _, _ = conv("conv4 fusion 1xD", "fusion", t, D, 20, 400, 1, kw=D, ph=0)
    return [a, p1, b, p2, c, f, Op("MAXPOOL", "pool global", "pool", t, 1, 400, kh=t),
            fc("classifier", "head", 1, 400, K)]


def cnn_har_ms(T: int, D: int, K: int) -> float:
    """Estimated CNN-HAR latency in ms on the nRF5340 (kernels only, without local response normalization)."""
    return milliseconds(cnn_har_ops(T, D, K))


# cycles = fixed + per_pixel * pixels + per_element * elements + per_mac * MACs, fitted on the kernel grid
# (mcu/results/nrf5340_cmsisnn_grid.csv); filled in by mcu/fit_latency.py.
COEFFS: dict[str, tuple[float, float, float, float]] = {
    "ADD": (0.0, 384.57, 126.88, 0.000),
    "AVGPOOL": (0.0, 1155.78, 8.06, 0.000),
    "CONV": (4307.3, 934.29, 56.78, 2.448),
    "CONV 1x1": (996.6, 40.88, 52.80, 1.771),
    "CONV 1x1 strided": (7506.8, 11.98, 69.59, 2.834),
    "DW mult1": (5274.4, 418.38, 32.33, 18.270),
    "DW mult4k": (0.0, 359.15, 82.23, 3.759),
    "DW mult4k time": (0.0, 229.04, 97.99, 10.486),
    "DW multX": (0.0, 425.93, 209.03, 18.787),
    "FC": (312.4, 279.30, 78.21, 2.253),
    "LEAKYRELU": (0.0, 187.14, 20.39, 0.000),
    "LUT": (0.0, 120.15, 9.00, 0.000),
    "MAXPOOL": (0.0, 1317.46, 7.95, 0.000),
    "MUL": (0.0, 306.91, 53.50, 0.000),
    "REDUCEMAX": (0.0, 527.80, 112.97, 0.000),
    "SOFTMAX": (0.0, 448.95, 693.67, 0.000),
    "TRANSPOSE": (0.0, 199.12, 6.25, 0.000),
}


def cycles(op: Op) -> float:
    fixed, per_pixel, per_element, per_mac = COEFFS[op.kernel()]
    pixels, elements, macs = op.features()
    return fixed + per_pixel * pixels + per_element * elements + per_mac * macs


def milliseconds(ops: list[Op], clock_mhz: float = CLOCK_MHZ) -> float:
    return sum(cycles(o) for o in ops) / (clock_mhz * 1e3)


def nano_har_ms(T: int, D: int, K: int, config: NanoHARConfig | None = None, *, fold: bool = True,
                **overrides) -> float:
    """Estimated NanoHAR latency in ms on the nRF5340 (Cortex-M33, CMSIS-NN, 128 MHz)."""
    return milliseconds(nano_har_ops(T, D, K, config, fold=fold, **overrides))


def micro_har_ops(T: int, D: int, K: int, config: NanoHARConfig | None = None, *, fold: bool = True,
                  **overrides) -> list[Op]:
    return nano_har_ops(T, D, K, config or micro_har_config(), fold=fold, **overrides)


def micro_har_ms(T: int, D: int, K: int, config: NanoHARConfig | None = None, *, fold: bool = True,
                 **overrides) -> float:
    return nano_har_ms(T, D, K, config or micro_har_config(), fold=fold, **overrides)


def liteway_ms(T: int, D: int, K: int, *, fold: bool = True) -> float:
    """Estimated LITEWAY-Light latency in ms on the nRF5340 (Cortex-M33, CMSIS-NN, 128 MHz)."""
    return milliseconds(liteway_ops(T, D, K, fold=fold))
