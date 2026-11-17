"""Baselines ported from har-benchmarking: cost models against the PyTorch modules, random-forest features."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from nano_har import cost  # noqa: E402
from nano_har.baselines import LITEWAYClassifier, RandomForestHAR, TinierHARClassifier  # noqa: E402
from nano_har.baselines.random_forest import FEATURES, minimal_features  # noqa: E402
from nano_har.registry import MODELS  # noqa: E402

SHAPES = [(150, 9, 6), (60, 3, 6), (300, 52, 12), (75, 45, 19), (151, 7, 11)]


def hooked_macs(model: nn.Module, T: int, D: int) -> int:
    """MACs of convolutions, linear layers and GRUs, counted on a forward pass."""
    total = 0

    def conv(m, i, o):
        nonlocal total
        k = m.kernel_size[0] * (m.kernel_size[1] if len(m.kernel_size) > 1 else 1)
        total += o[0].numel() * (m.in_channels // m.groups) * k

    def linear(m, i, o):
        nonlocal total
        total += o[0].numel() * m.in_features

    def gru(m, i, o):
        nonlocal total
        directions = 2 if m.bidirectional else 1
        total += directions * 3 * (m.input_size * m.hidden_size + m.hidden_size ** 2) * i[0].shape[1]

    hooks = {nn.Conv1d: conv, nn.Conv2d: conv, nn.Linear: linear, nn.GRU: gru}
    for mod in model.modules():
        if type(mod) in hooks:
            mod.register_forward_hook(hooks[type(mod)])
    with torch.no_grad():
        model.eval()(torch.zeros(1, T, D))
    return total


@pytest.mark.parametrize("T, D, K", SHAPES)
@pytest.mark.parametrize("model, cost_fn", [(LITEWAYClassifier, cost.liteway), (TinierHARClassifier, cost.tinierhar)],
                         ids=["liteway", "tinierhar"])
def test_cost_model_matches_the_module(model, cost_fn, T, D, K):
    m = model(D, K, T)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) - bn_params(m) == cost_fn(T, D, K).params
    assert hooked_macs(m, T, D) == cost_fn(T, D, K).macs


def bn_params(m: nn.Module) -> int:
    return sum(p.numel() for mod in m.modules() if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d))
               for p in mod.parameters(recurse=False))


def test_minimal_features_follow_tsfresh_definitions():
    x = np.random.default_rng(0).normal(size=(4, 30, 3))
    f = minimal_features(x).reshape(4, 3, len(FEATURES))
    c = 1  # second channel
    assert np.allclose(f[:, c, FEATURES.index("mean")], x[:, :, c].mean(1))
    assert np.allclose(f[:, c, FEATURES.index("standard_deviation")], x[:, :, c].std(1, ddof=0))
    assert np.allclose(f[:, c, FEATURES.index("absolute_maximum")], np.abs(x[:, :, c]).max(1))
    assert np.allclose(f[:, c, FEATURES.index("root_mean_square")], np.sqrt((x[:, :, c] ** 2).mean(1)))
    assert np.all(f[:, :, FEATURES.index("length")] == 30)


def test_random_forest_fits_predicts_and_scores_like_a_network():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    x = y[:, None, None] + 0.3 * rng.normal(size=(300, 40, 2))
    rf = RandomForestHAR(2, 3, 40, seed=1).fit(x, y)
    assert (rf.predict(x) == y).mean() > 0.95
    scores = rf(torch.as_tensor(x[:5], dtype=torch.float32))
    assert scores.shape == (5, 3) and torch.equal(scores.argmax(1), torch.as_tensor(rf.predict(x[:5])))
    assert rf.n_nodes > 100 and sum(p.numel() for p in rf.parameters()) == 0
    assert "random-forest" in MODELS
