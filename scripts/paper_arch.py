"""Architecture numbers of the paper (Section 4): MicroHAR's cost per block and its estimated MCU latency.

MicroHAR is the variant with full mixing convolutions and a ReLU after Stem 1 (scripts/paper_models.py): its blocks
are arch/ex/<block>/..., its totals arch/ex/mh/...; MicroHAR-Fast (depthwise-separable mixing) has arch/ex/fast/....

    uv run python scripts/paper_arch.py --paper-dir ../NanoHAR

Writes `variables-arch.tex` (keys `arch/...`, used as \\nv{arch/...}). Parameters come from the PyTorch model
(BatchNorm excluded), MACs from micro_har.cost, and latency from the per-kernel latency model in micro_har.latency
(nRF5340, CMSIS-NN, deployment layout), which the paper validates in Section 3. MicroHAR's latency is an estimate
until it is measured on the board.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from micro_har import cost, latency
from micro_har.benchmark import DATASETS
from micro_har.config import FEW_CHANNELS, micro_har_config
from micro_har.micro_har import MicroHAR
from micro_har.model import count_parameters

# Running example of the paper: 3 s at 50 Hz, C = 9 sensor channels, K = 12 classes.
T, C, K = 150, 9, 12
BLOCKS = ["stem1", "stem2", "strided0", "extra0", "extra1", "fusion", "pool", "classifier"]


def fmt_int(x: float) -> str:
    return f"{x:,.0f}".replace(",", "{,}")


def fmt_k(x: float) -> str:
    return f"{x / 1e3:.1f}k"


def fmt_ms(x: float) -> str:
    return f"{x:.1f}" if x >= 1 else f"{x:.2f}"


def block_of(op_name: str) -> str:
    return op_name.split()[0]


MAIN = dict(full_mix=True, stem1_linear=False)  # MicroHAR
FAST = dict(stem1_linear=False)  # MicroHAR-Fast


def example() -> dict[str, str]:
    v: dict[str, str] = {}
    cfg = micro_har_config(**MAIN)
    model = MicroHAR(C, K, T, cfg)
    params = {"stem1": count_parameters(model.encoder[0]), "stem2": count_parameters(model.encoder[1]),
              "strided0": count_parameters(model.encoder[2]), "extra0": count_parameters(model.encoder[3]),
              "extra1": count_parameters(model.encoder[4]), "fusion": count_parameters(model.fusion),
              "pool": 0, "classifier": count_parameters(model.classifier)}
    assert len(model.encoder) == 5 and sum(params.values()) == count_parameters(model) == cost.micro_har(T, C, K, cfg).params
    macs, ms = defaultdict(int), defaultdict(float)
    for op in latency.micro_har_ops(T, C, K, cfg):
        macs[block_of(op.name)] += op.macs
        ms[block_of(op.name)] += latency.milliseconds([op])
    assert set(macs) == set(BLOCKS) and sum(macs.values()) == cost.micro_har(T, C, K, cfg).macs
    total_ms = sum(ms.values())
    for b in BLOCKS:
        v[f"arch/ex/{b}/params"] = fmt_int(params[b])
        v[f"arch/ex/{b}/macs"] = fmt_k(macs[b]) if macs[b] else "0"
        v[f"arch/ex/{b}/ms"] = fmt_ms(ms[b])
        v[f"arch/ex/{b}/share"] = f"{100 * ms[b] / total_ms:.0f}"
    v["arch/ex/mixing/params"] = fmt_int(sum(params[b] for b in ("strided0", "extra0", "extra1")))
    v["arch/ex/stems/share"] = f"{100 * (ms['stem1'] + ms['stem2']) / total_ms:.0f}"
    v["arch/ex/r"] = str(model.config.virtual_sensors)

    mh, lw, cnn = cost.micro_har(T, C, K, cfg), cost.liteway_light(T, C, K), cost.cnn_har(T, C, K)
    lw_ms = latency.liteway_ms(T, C, K)
    v["arch/ex/mh/params"], v["arch/ex/mh/macs"], v["arch/ex/mh/ms"] = fmt_int(mh.params), fmt_k(mh.macs), fmt_ms(total_ms)
    v["arch/ex/lw/params"], v["arch/ex/lw/macs"], v["arch/ex/lw/ms"] = fmt_int(lw.params), fmt_k(lw.macs), fmt_ms(lw_ms)
    fast = cost.micro_har(T, C, K, micro_har_config(**FAST))
    fast_ms = latency.micro_har_ms(T, C, K, micro_har_config(**FAST))
    v["arch/ex/fast/params"], v["arch/ex/fast/macs"], v["arch/ex/fast/ms"] = (
        fmt_int(fast.params), fmt_k(fast.macs), fmt_ms(fast_ms))
    v["arch/ex/fast/ratio/ms"] = f"{fast_ms / lw_ms:.2f}"
    # Baselines without a kernel cost model (recurrent, attention, or MLP-mixer operators): parameters and MACs only.
    for tag, fn in (("lwfull", cost.liteway), ("tinier", cost.tinierhar), ("tiny", cost.tiny_har), ("mlp", cost.mlp_har)):
        c = fn(T, C, K)
        v[f"arch/ex/{tag}/params"] = fmt_int(c.params) if c.params < 1e4 else f"{c.params / 1e3:.1f}k"
        v[f"arch/ex/{tag}/macs"] = fmt_k(c.macs) if c.macs < 1e6 else f"{c.macs / 1e6:.2f}M"
    v["arch/ex/cnn/params"], v["arch/ex/cnn/macs"] = f"{cnn.params / 1e3:.1f}k", f"{cnn.macs / 1e6:.2f}M"
    # Lower bound: the cost model has no local response normalization (no CMSIS-NN kernel), see latency.cnn_har_ops.
    v["arch/ex/cnn/ms"] = f"{latency.cnn_har_ms(T, C, K):.0f}"
    v["arch/ex/ratio/params"] = f"{mh.params / lw.params:.2f}"
    v["arch/ex/ratio/macs"] = f"{mh.macs / lw.macs:.2f}"
    v["arch/ex/ratio/ms"] = f"{total_ms / lw_ms:.2f}"
    v["arch/ex/lw/projection/params"] = fmt_int(8 * C * 16)  # LITEWAY-Light's shared 1x1 projection, 8C -> 16
    # % of LITEWAY-Light's parameters in its projection on UCI-HAR (T = 150, C = 9, K = 6), next to its MCU profile (Sec. 3.1)
    v["arch/uci_har/lw/projection/share"] = f"{100 * 8 * 9 * 16 / cost.liteway_light(150, 9, 6).params:.0f}"
    v["arch/ex/cnn/fusion/params"] = fmt_int(20 * C * 400)  # CNN-HAR's 1 x C fusion convolution, 20 maps -> 400 (weights)

    # The earlier version: stem shortcuts and the sqrt rule (r = 4 here as well), to show what the shortcuts cost.
    old = latency.nano_har_ops(T, C, K)
    old_ms = latency.milliseconds(old)
    shortcut_ms = latency.milliseconds([o for o in old if o.group == "shortcuts"])
    v["arch/ex/old/ms"] = fmt_ms(old_ms)
    v["arch/ex/old/shortcuts/share"] = f"{100 * shortcut_ms / old_ms:.0f}"
    v["arch/ex/old/params"] = fmt_int(cost.nano_har(T, C, K).params)
    v["arch/ex/old/macs"] = fmt_k(cost.nano_har(T, C, K).macs)
    # Stem 1 with and without the deployment layout (regular conv on (T, C, 1) vs depthwise with multiplier 4).
    v["arch/ex/stem1/unfolded/ms"] = fmt_ms(latency.milliseconds(
        [o for o in latency.micro_har_ops(T, C, K, cfg, fold=False) if block_of(o.name) == "stem1"]))
    v["arch/ex/unfolded/ms"] = fmt_ms(latency.micro_har_ms(T, C, K, cfg, fold=False))
    # One mixing block (8 -> 8 maps, k = 5, 19 time steps, C channels): full convolution vs depthwise-separable,
    # with the depthwise conv per channel (unfolded) or on the (t, 1, C * 8) view (folded).
    t = (T + 7) // 8
    full, _, _ = latency.conv("full", "b", t, C, 8, 8, 5)
    pw, _, _ = latency.conv("pw", "b", t, C, 8, 8, 1, ph=0)
    dw_unfolded, _, _ = latency.dw("dw", "b", t, C, 8, 5)
    dw_folded, _, _ = latency.dw("dw", "b", t, 1, C * 8, 5)
    v["arch/ex/block/full/ms"] = fmt_ms(latency.milliseconds([full]))
    v["arch/ex/block/sep/unfolded/ms"] = fmt_ms(latency.milliseconds([dw_unfolded, pw]))
    v["arch/ex/block/sep/folded/ms"] = fmt_ms(latency.milliseconds([dw_folded, pw]))
    v["arch/ex/block/full/macs"] = fmt_k(full.macs)
    v["arch/ex/block/sep/macs"] = fmt_k(dw_folded.macs + pw.macs)
    v["arch/ex/block/full/params"], v["arch/ex/block/sep/params"] = fmt_int(5 * 8 * 8), fmt_int(5 * 8 + 8 * 8)
    v["arch/ex/block/full/paramratio"] = f"{5 * 8 * 8 / (5 * 8 + 8 * 8):.1f}"
    # Stem 2 as a full k x 1 conv (4 -> 8 maps at T/4 steps, unfolded) against its folded separable form: latency
    # ratio and the share of MicroHAR's latency it would add (cost model, Sec. 4.2).
    t2 = (T + 3) // 4
    s2_full, _, _ = latency.conv("full", "b", t2, C, 4, 8, 5)
    s2_dw, _, _ = latency.dw("dw", "b", t2, 1, C * 4, 5)
    s2_pw, _, _ = latency.conv("pw", "b", t2, C, 4, 8, 1, ph=0)
    s2_extra = latency.milliseconds([s2_full]) - latency.milliseconds([s2_dw, s2_pw])
    v["arch/ex/stem2/full/ratio"] = f"{latency.milliseconds([s2_full]) / latency.milliseconds([s2_dw, s2_pw]):.1f}"
    v["arch/ex/stem2/full/added"] = f"{100 * s2_extra / total_ms:.0f}"
    # Full-convolution ablation (full_mix): every mixing block as a full k x 1 conv, whole model.
    fm = cost.micro_har(T, C, K, full_mix=True)
    fm_ms = latency.micro_har_ms(T, C, K, full_mix=True)
    v["arch/ex/fullmix/params"], v["arch/ex/fullmix/macs"], v["arch/ex/fullmix/ms"] = (
        fmt_int(fm.params), fmt_k(fm.macs), fmt_ms(fm_ms))
    v["arch/ex/fullmix/ratio/params"] = f"{fm.params / fast.params:.2f}"
    v["arch/ex/fullmix/ratio/ms"] = f"{fm_ms / fast_ms:.2f}"
    # Activation sizes (int8 bytes) of the running example.
    t1, t2, t3 = (T + 1) // 2, (T + 3) // 4, (T + 7) // 8
    for key, n in (("input", T * C), ("stem1", 4 * t1 * C), ("stem2", 8 * t2 * C), ("blocks", 8 * t3 * C)):
        v[f"arch/ex/act/{key}"] = fmt_int(n)
    v["arch/ex/t1"], v["arch/ex/t2"], v["arch/ex/t3"] = str(t1), str(t2), str(t3)
    # Activation peak (int8 bytes, no scratch buffers): input + output of each conv operator, plus the short view
    # while the extra blocks run.
    short = 8 * t3 * C
    peak = 0
    for op in latency.micro_har_ops(T, C, K, cfg):
        if op.kind in ("CONV", "DW"):
            live = op.h * op.w * op.c + op.features()[1] + (short if block_of(op.name).startswith("extra") else 0)
            peak = max(peak, live)
    v["arch/ex/act/peak"] = fmt_int(peak)
    v["arch/ex/act/peak/kb"] = f"{peak / 1024:.1f}"
    return v


def datasets() -> dict[str, str]:
    v: dict[str, str] = {}
    lat, par, mac, r = {}, {}, {}, {}
    for ds in DATASETS:
        lat[ds.id] = latency.micro_har_ms(ds.T, ds.C, ds.K) / latency.liteway_ms(ds.T, ds.C, ds.K)
        par[ds.id] = cost.micro_har(ds.T, ds.C, ds.K).params / cost.liteway_light(ds.T, ds.C, ds.K).params
        mac[ds.id] = cost.micro_har(ds.T, ds.C, ds.K).macs / cost.liteway_light(ds.T, ds.C, ds.K).macs
        r[ds.id] = micro_har_config().resolve(ds.T, ds.C).virtual_sensors
        v[f"arch/{ds.id}/r"] = str(r[ds.id])
        v[f"arch/{ds.id}/ratio/ms"] = f"{lat[ds.id]:.2f}"
        v[f"arch/{ds.id}/ratio/params"] = f"{par[ds.id]:.2f}"
        v[f"arch/{ds.id}/ms"] = fmt_ms(latency.micro_har_ms(ds.T, ds.C, ds.K))
        v[f"arch/{ds.id}/lw/ms"] = fmt_ms(latency.liteway_ms(ds.T, ds.C, ds.K))
        v[f"arch/{ds.id}/params"] = fmt_int(cost.micro_har(ds.T, ds.C, ds.K).params)
    for name, d in (("ms", lat), ("params", par), ("macs", mac)):
        v[f"arch/ratio/{name}/min"] = f"{min(d.values()):.2f}"
        v[f"arch/ratio/{name}/max"] = f"{max(d.values()):.2f}"
        v[f"arch/ratio/{name}/mean"] = f"{np.mean(list(d.values())):.2f}"
        v[f"arch/ratio/{name}/n/below"] = str(sum(x < 1 for x in d.values()))
    above = [ds for ds in DATASETS if par[ds.id] >= 1]
    v["arch/ratio/params/above/names"] = ", ".join(ds.name for ds in above) or "none"
    below = [x for ds_id, x in par.items() if x < 1]
    v["arch/ratio/params/below/max"] = f"{max(below):.2f}"
    v["arch/r/few"] = str(FEW_CHANNELS)
    for value in (2, 4):
        v[f"arch/r/n/{value}"] = str(sum(x == value for x in r.values()))
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", type=Path, default=Path("../NanoHAR"))
    args = ap.parse_args()
    v = {**example(), **datasets()}
    lines = ["% Generated by micro-har/scripts/paper_arch.py. Do not edit by hand."]
    lines += [f"\\nvdef{{{k}}}{{{val}}}" for k, val in sorted(v.items())]
    out = args.paper_dir / "variables-arch.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(v)} keys to {out}")


if __name__ == "__main__":
    main()
