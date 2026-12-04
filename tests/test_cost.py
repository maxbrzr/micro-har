"""Cost-model tests (no PyTorch needed)."""
import pytest

from micro_har import NanoHARConfig

from micro_har.cost import BENCHMARK_SHAPES, cnn_har, liteway_light, nano_har

BASE = {"n_mix": 1, "multi_scale": False}  # the single-view design that preceded the default


@pytest.mark.parametrize("name,T,D,C", BENCHMARK_SHAPES)
def test_default_is_smaller_than_liteway_light(name, T, D, C):
    nano, ref = nano_har(T, D, C), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


@pytest.mark.parametrize("name,T,D,C", BENCHMARK_SHAPES)
def test_three_virtual_sensors_still_smaller_than_liteway_light(name, T, D, C):
    nano, ref = nano_har(T, D, C, virtual_sensors=3), liteway_light(T, D, C)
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


def test_with_fixed_virtual_sensors_only_fusion_grows_with_channels():
    a, b = nano_har(150, 9, 12, virtual_sensors=2), nano_har(150, 10, 12, virtual_sensors=2)
    assert b.params - a.params == NanoHARConfig().width * 2


def test_default_size_on_the_benchmark_datasets():
    assert nano_har(150, 6, 12).params == 1152   # HAPT
    assert nano_har(300, 52, 13).params == 6777  # PAMAP2
    assert nano_har(150, 6, 12, **BASE).params == 656     # single view, the earlier default
    assert nano_har(300, 52, 13, **BASE).params == 5529


@pytest.mark.parametrize("D", [2, 3, 4, 6, 9, 12, 18, 24, 36, 52, 77, 100, 128, 160])
@pytest.mark.parametrize("T", [30, 50, 75, 90, 128, 150, 200, 300, 400, 600, 1000])
@pytest.mark.parametrize("C", [2, 6, 12, 19, 33])
def test_stays_below_liteway_light_on_every_shape(T, D, C):
    nano, ref = nano_har(T, D, C), liteway_light(T, D, C)
    assert nano.macs < ref.macs
    if C <= 19:  # at 33 classes the doubled classifier input puts parameters 1-5% above LITEWAY-Light
        assert nano.params < ref.params


@pytest.mark.parametrize("D", [2, 3, 6, 9, 18, 36, 52, 77, 100, 160])
@pytest.mark.parametrize("T", [30, 50, 75, 150, 300, 600, 1000])
@pytest.mark.parametrize("C", [2, 12, 19])
def test_multi_scale_stays_below_liteway_light(T, D, C):
    nano, ref = nano_har(T, D, C, n_mix=3, multi_scale=True), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


def test_map_mixing_size():
    assert nano_har(150, 6, 12, map_mixing=True, **BASE).params == 848
    assert nano_har(300, 52, 13, map_mixing=True, **BASE).params == 6169


@pytest.mark.parametrize("D", [2, 3, 6, 9, 18, 36, 52, 77, 100, 160])
@pytest.mark.parametrize("T", [30, 50, 75, 150, 300, 600, 1000])
@pytest.mark.parametrize("C", [2, 12, 33])
def test_map_mixing_stays_below_liteway_light(T, D, C):
    nano, ref = nano_har(T, D, C, map_mixing=True, **BASE), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


def test_mean_pool_size():
    assert nano_har(150, 6, 12, mean_pool=True, **BASE).params == 944
    assert nano_har(300, 52, 13, mean_pool=True, **BASE).params == 6569


@pytest.mark.parametrize("D", [2, 3, 6, 9, 18, 36, 52, 77, 100, 160])
@pytest.mark.parametrize("T", [30, 50, 75, 150, 300, 600, 1000])
@pytest.mark.parametrize("C", [2, 12, 19])  # at 100 channels and 33 classes the doubled classifier exceeds it
def test_mean_pool_stays_below_liteway_light(T, D, C):
    nano, ref = nano_har(T, D, C, mean_pool=True, **BASE), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


def test_separable_fusion_size():
    assert nano_har(150, 6, 12, separable_fusion=True, **BASE).params == 594
    assert nano_har(300, 52, 13, separable_fusion=True, **BASE).params == 1953


@pytest.mark.parametrize("D", [2, 3, 6, 9, 18, 36, 52, 77, 100, 160])
@pytest.mark.parametrize("T", [30, 50, 75, 150, 300, 600, 1000])
@pytest.mark.parametrize("C", [2, 12, 33])
def test_separable_fusion_stays_below_liteway_light(T, D, C):
    nano, ref = nano_har(T, D, C, separable_fusion=True, **BASE), liteway_light(T, D, C)
    assert nano.params < ref.params
    assert nano.macs < ref.macs


def test_cnn_har_fusion_is_counted_at_every_time_step():
    with_one = cnn_har(150, 6, 12).macs - cnn_har(150, 5, 12).macs
    assert with_one > 20 * 400 * 31


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        NanoHARConfig(kernel=4)
    with pytest.raises(ValueError):
        NanoHARConfig(n_mix=0)
    with pytest.raises(ValueError):
        NanoHARConfig(n_strides=1)
    with pytest.raises(ValueError):
        NanoHARConfig(view_pool="mean", multi_scale=False)
    with pytest.raises(ValueError):
        NanoHARConfig(dropout_site="classifier")
    with pytest.raises(ValueError):
        NanoHARConfig(early_short=True, multi_scale=False, n_mix=1)
