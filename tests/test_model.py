"""Model tests: shapes, agreement with the cost model, int8-friendly operators."""
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from nano_har import NanoHAR, NanoHARConfig, count_parameters  # noqa: E402
from nano_har.cost import BENCHMARK_SHAPES, nano_har  # noqa: E402

VARIANTS = [
    {},
    {"rank": 8},
    {"full_stem": False},
    {"antialias": True},
    {"dw_act": True},
    {"n_mix": 2},
    {"gate": False},
    {"width": 12, "stem_width": 6},
]


@pytest.mark.parametrize("overrides", VARIANTS)
@pytest.mark.parametrize("name,T,D,C", BENCHMARK_SHAPES + [("odd length", 101, 7, 5)])
def test_output_shape_and_cost_model_agree(name, T, D, C, overrides):
    model = NanoHAR(D, C, **overrides).eval()
    with torch.no_grad():
        out = model(torch.randn(3, T, D))
    assert out.shape == (3, C)
    assert count_parameters(model) == nano_har(T, D, C, **overrides).params


def test_accepts_4d_input_and_rejects_wrong_channel_count():
    model = NanoHAR(9, 12).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 1, 150, 9)).shape == (2, 12)
    with pytest.raises(ValueError):
        model(torch.randn(2, 150, 8))


def test_trains_one_step():
    model = NanoHAR(9, 12)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randn(16, 150, 9), torch.randint(0, 12, (16,))
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    opt.step()


def test_only_int8_friendly_activations():
    banned = (nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU, nn.Hardswish)
    model = NanoHAR(9, 12, NanoHARConfig(dw_act=True, antialias=True, n_mix=2))
    assert not any(isinstance(m, banned) for m in model.modules())


def test_config_object_and_overrides_combine():
    model = NanoHAR(9, 12, NanoHARConfig(rank=8), unify=32)
    assert model.config.rank == 8 and model.config.unify == 32
