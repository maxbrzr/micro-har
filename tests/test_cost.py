"""Cost-model tests (no PyTorch needed)."""
import pytest

from nano_har import NanoHARConfig
from nano_har.cost import BENCHMARK_SHAPES, cnn_har, liteway_light, nano_har


@pytest.mark.parametrize("name,T,D,C", BENCHMARK_SHAPES)
def test_default_is_smaller_than_liteway_light(name, T, D, C):
    nano, ref = nano_har(T, D, C), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


@pytest.mark.parametrize("name,T,D,C", BENCHMARK_SHAPES)
def test_rank8_still_smaller_than_liteway_light(name, T, D, C):
    nano, ref = nano_har(T, D, C, rank=8), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


def test_liteway_light_matches_paper_order_of_magnitude():
    # LITEWAY paper, Fig. 2 (incl. BN): pamap2 4.15K params / 503.9K MACs, oppo 15.2K / 1.95M.
    # Our count excludes BN, so params land ~10% and MACs ~1/3 below; check within that band.
    for (T, D, C, p_paper, m_paper) in [(132, 18, 12, 4150, 503.9e3), (120, 77, 18, 15200, 1.95e6)]:
        c = liteway_light(T, D, C)
        assert 0.8 < c.params / p_paper < 1.0
        assert 0.55 < c.macs / m_paper < 0.8


def test_cnn_har_params_match_harena_average_scale():
    # HARena reports a mean of 216.9k params for CNN-HAR; at ~25 channels we should be close.
    assert 180_000 < cnn_har(150, 25, 12).params < 240_000


def test_only_unification_and_classifier_grow_with_channels():
    a, b = nano_har(150, 9, 12), nano_har(150, 10, 12)
    cfg = NanoHARConfig()
    assert b.params - a.params == cfg.rank * cfg.unify


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        NanoHARConfig(kernel=4)
    with pytest.raises(ValueError):
        NanoHARConfig(n_mix=0)
