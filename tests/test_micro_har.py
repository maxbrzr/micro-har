"""MicroHAR: NanoHAR with its CMSIS-NN-oriented configuration (no stem shortcuts, linear stem 1, r = 2 / 4 / 8)."""
import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn  # noqa: E402

from nano_har import cost, latency  # noqa: E402
from nano_har.benchmark import DATASETS  # noqa: E402
from nano_har.config import NanoHARConfig, micro_har_config  # noqa: E402
from nano_har.micro_har import MicroHAR  # noqa: E402
from nano_har.model import NanoHAR, count_parameters  # noqa: E402
from nano_har.registry import build_model, canonical_model, parse_model_spec  # noqa: E402


@pytest.mark.parametrize("D, r", [(1, 1), (2, 2), (3, 2), (4, 4), (6, 4), (9, 4), (15, 4), (16, 8), (18, 8), (52, 8),
                                  (200, 8)])
def test_pow2_rule_gives_two_four_or_eight(D, r):
    assert micro_har_config().resolve(150, D).virtual_sensors == r


def test_pow2_rule_rejects_the_sqrt_knobs():
    with pytest.raises(ValueError):
        NanoHARConfig(fusion_rule="pow2", max_fused=48)
    with pytest.raises(ValueError):
        NanoHARConfig(fusion_rule="pow2", fusion_scale=0.5)
    with pytest.raises(ValueError):
        NanoHARConfig(fusion_rule="cube")


def test_nano_har_default_is_unchanged():
    assert NanoHARConfig().fusion_rule == "sqrt" and NanoHARConfig().residual and not NanoHARConfig().stem1_linear
    assert NanoHARConfig().resolve(150, 6).virtual_sensors == 3


@pytest.mark.parametrize("ds", DATASETS, ids=lambda d: d.id)
def test_micro_har_matches_its_cost_model_and_runs(ds):
    model = MicroHAR(ds.C, ds.K, ds.T)
    assert count_parameters(model) == cost.micro_har(ds.T, ds.C, ds.K).params
    assert model.config.virtual_sensors in (2, 4, 8)
    assert sum(o.macs for o in latency.micro_har_ops(ds.T, ds.C, ds.K)) == cost.micro_har(ds.T, ds.C, ds.K).macs
    assert model(torch.randn(2, ds.T, ds.C)).shape == (2, ds.K)


def test_micro_har_has_no_shortcuts_and_a_linear_stem_1():
    model = MicroHAR(9, 6, 150)
    stem1 = model.encoder[0]
    assert not any(isinstance(m, nn.ReLU) for m in stem1.modules())
    reference = NanoHAR(9, 6, 150, residual=False, stem1_linear=True, virtual_sensors=4)
    assert [tuple(p.shape) for p in model.parameters()] == [tuple(p.shape) for p in reference.parameters()]
    assert count_parameters(model) < count_parameters(NanoHAR(9, 6, 150))


def test_micro_har_is_faster_than_nano_har_and_liteway_on_every_dataset():
    for ds in DATASETS:
        ms = latency.micro_har_ms(ds.T, ds.C, ds.K)
        assert ms < latency.nano_har_ms(ds.T, ds.C, ds.K, max_fused=48.0)
        assert ms < 0.5 * latency.liteway_ms(ds.T, ds.C, ds.K)


def test_registry_builds_micro_har_with_and_without_options():
    assert canonical_model("micro-har") == "micro-har"
    assert canonical_model("micro-har+residual=false,stem1_linear=true") == "micro-har"
    assert canonical_model("micro-har+relu_mid=true") == "micro-har+relu_mid=true"
    assert parse_model_spec("micro-har+virtual_sensors=6") == ("micro-har", {"virtual_sensors": 6})
    plain, ablation = build_model("micro-har", 150, 9, 6), build_model("micro-har+relu_mid=true", 150, 9, 6)
    assert type(plain) is MicroHAR and type(ablation) is MicroHAR and ablation.config.relu_mid
    assert not ablation.config.residual
    with pytest.raises(ValueError):
        parse_model_spec("micro-har+max_fused=48")


@pytest.mark.parametrize("T,D,K", [(60, 3, 6), (150, 9, 12), (300, 52, 12)])
def test_full_mix_ablation_matches_cost_and_latency_models(T, D, K):
    from nano_har import cost, latency
    from nano_har.micro_har import MicroHAR
    from nano_har.model import count_parameters
    model = MicroHAR(D, K, T, full_mix=True)
    assert model(torch.randn(2, T, D)).shape == (2, K)
    assert count_parameters(model) == cost.micro_har(T, D, K, full_mix=True).params
    assert cost.micro_har(T, D, K, full_mix=True).params > cost.micro_har(T, D, K).params
    assert latency.micro_har_ms(T, D, K, full_mix=True) > latency.micro_har_ms(T, D, K)
