"""Latency model: operator lists agree with the cost model and the measured firmware lists, estimates reproduce
the on-device measurements (mcu/results)."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from micro_har import cost, latency
from micro_har.benchmark import DATASETS, EXTRA_DATASETS
from micro_har.config import NanoHARConfig

ROOT = Path(__file__).resolve().parents[1]
MCU = ROOT / "mcu"

SUPPORTED = [
    {},
    {"max_fused": 48.0},
    {"residual": False},
    {"fine_blocks": 1},
    {"fine_blocks": 1, "fine_mix": True},
    {"fine_blocks": 1, "residual": False, "max_fused": 48.0},
    {"n_strides": 2},
    {"n_strides": 4},
    {"n_mix": 3, "mix_residual": True},
    {"multi_scale": False, "n_mix": 1},
    {"early_short": True},
    {"short_after": 1},
    {"relu_mid": True},
    {"virtual_sensors": 4},
    {"stem_shortcuts": "stem1"},
    {"stem_shortcuts": "stem2"},
    {"residual": False, "stem_act": "leaky"},
    {"residual": False, "stem1_linear": True},
]


@pytest.mark.parametrize("overrides", SUPPORTED)
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("ds", [d for d in DATASETS if d.id in ("wisdm", "uci_har", "w_har", "pamap2", "sad")],
                         ids=lambda d: d.id)
def test_operator_macs_equal_the_cost_model(ds, fold, overrides):
    ops = latency.nano_har_ops(ds.T, ds.C, ds.K, fold=fold, **overrides)
    assert sum(o.macs for o in ops) == cost.nano_har(ds.T, ds.C, ds.K, **overrides).macs


def test_liteway_operator_macs_match_the_cost_model():
    for ds in DATASETS:
        ops_macs = sum(o.macs for o in latency.liteway_ops(ds.T, ds.C, ds.K))
        # the attention's elementwise weighting is a MUL operator, not counted as MACs
        assert abs(ops_macs / cost.liteway_light(ds.T, ds.C, ds.K).macs - 1) < 0.02


def test_shortcut_alternatives_are_cheaper_than_the_shortcuts():
    for ds in DATASETS:
        full = latency.nano_har_ms(ds.T, ds.C, ds.K)
        none = latency.nano_har_ms(ds.T, ds.C, ds.K, residual=False)
        for o in ({"stem_shortcuts": "stem1"}, {"stem_shortcuts": "stem2"}):
            assert none < latency.nano_har_ms(ds.T, ds.C, ds.K, **o) < full
        assert none < latency.nano_har_ms(ds.T, ds.C, ds.K, residual=False, stem_act="leaky") < full
        assert latency.nano_har_ms(ds.T, ds.C, ds.K, residual=False, stem1_linear=True) == none


def test_unsupported_options_raise():
    for o in ({"attention_pool": True, "multi_scale": False}, {"map_mixing": True}, {"dilate": True}):
        with pytest.raises(NotImplementedError):
            latency.nano_har_ops(150, 9, 6, **o)


def _gen_ops():
    sys.path.insert(0, str(MCU))
    import gen_ops
    return gen_ops


@pytest.mark.parametrize("fold", [False, True])
def test_operators_match_the_measured_firmware_lists(fold):
    g = _gen_ops()
    by_id = {d.id: d for d in DATASETS + EXTRA_DATASETS}  # the kernel benchmark set predates the 2026-11-19 swap
    for i in g.BENCH_DATASETS:
        ds = by_id[i]
        cfg = NanoHARConfig(max_fused=48 if i in g.CAPPED else 120)
        measured = g.nano_har(ds, cfg, fold=fold) + g.liteway(ds, fold=fold)
        ours = latency.nano_har_ops(ds.T, ds.C, ds.K, cfg, fold=fold) + latency.liteway_ops(ds.T, ds.C, ds.K, fold=fold)
        key = lambda o: (o.kind, o.h, o.w, o.c, o.kh, o.kw, o.s, o.oc, o.mult, o.rows, o.n_in, o.n_out, o.elems)  # noqa: E731
        assert sorted(map(key, ours)) == sorted(map(key, measured))


def test_estimates_reproduce_the_measured_model_latency():
    g = _gen_ops()
    ops = {(o.model, o.dataset, o.name): o for o in g.models()}
    totals = defaultdict(lambda: [0.0, 0.0])
    names = {f for f in latency.Op.__dataclass_fields__}
    with (MCU / "results" / "nrf5340_cmsisnn_ops.csv").open() as f:
        for r in csv.DictReader(f):
            o = ops[(r["model"], r["dataset"], r["name"])]
            if o.model in ("probe", "king"):  # King's measurements used the buggy FC (findings 8.3)
                continue
            op = latency.Op(**{k: v for k, v in vars(o).items() if k in names})
            totals[(o.model, o.dataset)][0] += int(r["median_cycles"])
            totals[(o.model, o.dataset)][1] += latency.cycles(op)
    assert len(totals) == 16
    for (model, ds), (measured, predicted) in totals.items():
        assert abs(predicted / measured - 1) < 0.12, (model, ds, measured, predicted)


def test_folded_export_is_faster_and_nano_har_beats_liteway():
    for ds in DATASETS:
        nh = latency.nano_har_ms(ds.T, ds.C, ds.K)
        assert nh < latency.nano_har_ms(ds.T, ds.C, ds.K, fold=False)
        assert nh < latency.liteway_ms(ds.T, ds.C, ds.K)


def test_estimates_match_the_held_out_measurements():
    """MicroHAR, LITEWAY-Light (both layouts), and CNN-HAR measured on all datasets (findings 8.4, 8.5)."""
    cyc = {}
    for name in ("nrf5340_cmsisnn_micro.csv", "nrf5340_cmsisnn_baselines.csv"):
        with (MCU / "results" / name).open() as f:
            cyc.update({(r["model"], r["dataset"], r["name"]): int(r["median_cycles"]) for r in csv.DictReader(f)})
    models = {
        "microhar": lambda d: latency.micro_har_ops(d.T, d.C, d.K),
        "microhar_r8": lambda d: latency.micro_har_ops(d.T, d.C, d.K, virtual_sensors=8),  # r = 8 before 14.6
        "lwlight_fold": lambda d: latency.liteway_ops(d.T, d.C, d.K, fold=True),
        "lwlight": lambda d: latency.liteway_ops(d.T, d.C, d.K, fold=False),
        "cnnhar": lambda d: latency.cnn_har_ops(d.T, d.C, d.K),
    }
    n = 0
    for model, ops_of in models.items():
        for d in DATASETS + EXTRA_DATASETS:  # every measured shape, also those swapped out of the paper
            ops = ops_of(d)
            if not all((model, d.id, o.name) in cyc for o in ops):
                continue
            measured = sum(cyc[(model, d.id, o.name)] for o in ops)
            predicted = sum(latency.cycles(o) for o in ops)
            assert abs(predicted / measured - 1) < 0.16, (model, d.id, measured, predicted)
            n += 1
    # 54 shapes, plus WEAR, SAD, HHAR (2026-11-19): MicroHAR and both LW layouts 3 each, CNN-HAR 2; since the r = 4
    # cap (findings 14.6) MicroHAR has 7 new shapes, and its 8 earlier r = 8 shapes stay as microhar_r8
    assert n == 72
