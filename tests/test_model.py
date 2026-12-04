"""Model tests: shapes, agreement with the cost model, int8-friendly operators."""
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from micro_har import NanoHAR, NanoHARConfig, count_parameters  # noqa: E402
from micro_har.cost import BENCHMARK_SHAPES, nano_har  # noqa: E402
from micro_har.layers import AttentionPool, SensorDropout, SeparableFusion, SensorFusion  # noqa: E402

# The single-view model that was the default before multi_scale; ablations of that design are tested on it.
BASE = {"n_mix": 1, "multi_scale": False}

VARIANTS = [
    {},
    {"n_mix": 2},
    {"residual": False},
    {"virtual_sensors": 1},
    {"virtual_sensors": 3},
    {"width": 12, "stem_width": 6},
    {"attention_pool": True, "multi_scale": False},
    {"dropout": 0.0},
    {"separable_fusion": True},
    {"map_mixing": True},
    {"n_mix": 3, "mix_residual": True},
    {"n_mix": 3, "multi_scale": True},
    {"n_mix": 2, "multi_scale": True, "map_mixing": True},
    {"map_mixing": True, "n_mix": 2, "dropout": 0.0},
    {"mean_pool": True, "multi_scale": False},
    {"sensor_dropout": 0.1},
    {"mean_pool": True, "sensor_dropout": 0.1, "dropout": 0.0, "multi_scale": False},
    {"separable_fusion": True, "attention_pool": True, "n_mix": 2, "multi_scale": False},
    {**BASE},
    {"n_strides": 4},
    {"n_strides": 3, "virtual_sensors": 2},
    {"view_pool": "mixed"},
    {"view_pool": "mean"},
    {"dropout_site": "pooled"},
    {"view_pool": "mixed", "dropout_site": "pooled"},
    {"fusion_scale": 2.0},
    {"n_strides": 2},
    {"n_strides": 2, "multi_scale": False, "n_mix": 1},
    {"early_short": True},
    {"early_short": True, "n_strides": 4},
    {"early_short": True, "map_mixing": True},
    {"early_short": True, "separable_fusion": True},
    {"dilate": True},
    {"dilate": True, "n_strides": 2},
    {"dilate": True, "n_strides": 2, "mix_residual": True},
    {"short_after": 1},
    {"short_after": 1, "n_strides": 2, "dilate": True},
    {"short_after": 2, "n_mix": 4, "n_strides": 2, "dilate": True},
    {"fine_blocks": 1},
    {"fine_blocks": 1, "fine_mix": True},
    {"fine_blocks": 2, "n_strides": 4},
    {"fine_blocks": 1, "early_short": True},
    {"max_fused": 32.0},
    {"max_fused": 32.0, "residual": False, "fine_blocks": 1},
    {"relu_mid": True},
    {"stem_shortcuts": "stem1"},
    {"stem_shortcuts": "stem2"},
    {"stem_shortcuts": "none", "stem1_linear": True},
    {"residual": False, "stem_act": "leaky"},
    {"residual": False, "stem1_linear": True, "relu_mid": True},
    {"relu_mid": True, "max_fused": 48.0, "fine_blocks": 1, "fine_mix": True, "n_strides": 4},
    {"input_proj": 16},
    {"view_pool": "attention", "residual": False, "stem1_linear": True, "fusion_rule": "pow2"},
    {"input_proj": 16, "residual": False, "stem1_linear": True, "fusion_rule": "pow2"},
]


@pytest.mark.parametrize("overrides", VARIANTS)
@pytest.mark.parametrize("name,T,D,C", BENCHMARK_SHAPES + [("odd length", 101, 7, 5)])
def test_output_shape_and_cost_model_agree(name, T, D, C, overrides):
    model = NanoHAR(D, C, T, **overrides).eval()
    with torch.no_grad():
        out = model(torch.randn(3, T, D))
    assert out.shape == (3, C)
    assert count_parameters(model) == nano_har(T, D, C, **overrides).params


def test_accepts_4d_input_and_rejects_wrong_channel_count():
    model = NanoHAR(9, 12, 150).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 1, 150, 9)).shape == (2, 12)
    with pytest.raises(ValueError):
        model(torch.randn(2, 150, 8))


def test_trains_one_step():
    model = NanoHAR(9, 12, 150)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randn(16, 150, 9), torch.randint(0, 12, (16,))
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    opt.step()


def test_only_int8_friendly_activations():
    banned = (nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU, nn.Hardswish)
    assert not any(isinstance(m, banned) for m in NanoHAR(9, 12, 150, n_mix=2).modules())


def test_config_object_and_overrides_combine():
    model = NanoHAR(9, 12, 150, NanoHARConfig(n_mix=2), width=8)
    assert model.config.n_mix == 2 and model.config.width == 8


def test_fusion_happens_before_time_is_collapsed():
    model = NanoHAR(6, 12, 150).eval()
    h = torch.randn(2, 8, 19, 6)
    assert model.fusion(h).shape == (2, 24, 19, 1)


def test_fusion_sees_relative_timing_between_sensors():
    # Same per-sensor content; only the alignment between two channels differs.
    model = NanoHAR(6, 12, 150).eval()
    x = torch.randn(2, 150, 6)
    shifted = x.clone()
    shifted[:, :, 3] = shifted[:, :, 3].roll(40, dims=1)
    with torch.no_grad():
        assert not torch.allclose(model(x), model(shifted))


def test_virtual_sensors_cannot_exceed_channels():
    with pytest.raises(ValueError):
        NanoHAR(2, 5, 150, virtual_sensors=3)


def test_attention_pool_is_off_by_default_and_adds_only_its_scorer():
    plain, attentive = NanoHAR(6, 12, 150, **BASE), NanoHAR(6, 12, 150, attention_pool=True, **BASE)
    assert not hasattr(plain, "attention") and count_parameters(plain) == 656
    assert set(attentive.state_dict()) - set(plain.state_dict()) == {"attention.score.weight"}
    assert count_parameters(attentive) == 656 + 24
    assert attentive.eval()(torch.randn(2, 150, 6)).shape == (2, 12)


def test_attention_pool_averages_over_time_with_one_weighting():
    pool = AttentionPool(4)
    h = torch.ones(2, 4, 19, 1) * 3.0
    assert torch.allclose(pool(h), torch.ones(2, 4, 1) * 3.0)


@pytest.mark.parametrize("T,D,strides,sensors", [(150, 6, 3, 3), (300, 52, 4, 10), (75, 45, 3, 9), (90, 77, 3, 12), (1000, 200, 4, 15)])
def test_architecture_follows_the_input_shape(T, D, strides, sensors):
    model = NanoHAR(D, 8, T)
    assert (model.config.n_strides, model.config.virtual_sensors) == (strides, sensors)
    assert model.eval()(torch.randn(2, T, D)).shape == (2, 8)


def test_explicit_values_override_the_automatic_ones():
    cfg = NanoHAR(52, 13, 300, n_strides=3, virtual_sensors=2).config
    assert (cfg.n_strides, cfg.virtual_sensors) == (3, 2)


def test_dropout_is_on_by_default_and_only_active_in_training():
    assert isinstance(NanoHAR(6, 12, 150, dropout=0).dropout, nn.Identity)
    model = NanoHAR(6, 12, 150, **BASE)
    assert model.dropout.p == 0.3
    assert set(model.state_dict()) == set(NanoHAR(6, 12, 150, dropout=0, **BASE).state_dict())
    assert count_parameters(model) == 656
    x = torch.randn(4, 150, 6)
    model.train()
    assert not torch.equal(model(x), model(x))
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


@pytest.mark.parametrize("bad", [-0.1, 1.0])
def test_invalid_dropout_is_rejected(bad):
    with pytest.raises(ValueError):
        NanoHARConfig(dropout=bad)


@pytest.mark.parametrize("width,D,sensors", [(8, 6, 3), (12, 6, 2), (8, 52, 10), (12, 52, 7), (4, 6, 7)])
def test_virtual_sensors_keep_the_fused_features_as_width_changes(width, D, sensors):
    stem = max(1, width // 2)
    assert NanoHAR(D, 8, 150, width=width, stem_width=stem).config.virtual_sensors == min(sensors, D)


def test_fused_features_are_capped():
    cfg = NanoHAR(400, 8, 150).config
    assert cfg.width * cfg.virtual_sensors <= 120


def test_separable_fusion_is_off_by_default():
    assert isinstance(NanoHAR(6, 12, 150).fusion, SensorFusion)
    assert isinstance(NanoHAR(6, 12, 150, separable_fusion=True).fusion, SeparableFusion)


def test_separable_fusion_shares_sensor_weights_and_keeps_the_output_shape():
    fusion = SeparableFusion(8, 6, 3)
    assert fusion.sensors.weight.numel() == 18 and fusion.maps.weight.numel() == 64
    h = torch.randn(4, 8, 19, 6)
    assert fusion(h).shape == (4, 24, 19, 1)
    with torch.no_grad():
        fusion.eval()
        fusion.maps.weight.copy_(torch.eye(8).reshape(8, 8, 1, 1))
        y = fusion(h)
        virtual = h @ fusion.sensors.weight.squeeze().t()   # same matrix for all maps, (B, c, T', r)
        expected = fusion.bn(virtual.permute(0, 1, 3, 2).flatten(1, 2).unsqueeze(-1))
        assert torch.allclose(expected, y)


def test_separable_fusion_mixes_maps_across_time_aligned_features():
    fusion = SeparableFusion(8, 6, 3).eval()
    h = torch.randn(1, 8, 19, 6)
    altered = h.clone()
    altered[:, 2] += 1.0
    with torch.no_grad():
        changed = (fusion(altered) - fusion(h)).abs().flatten(2).sum(-1).squeeze(0)
    assert (changed > 0).sum() > 3  # one map's change reaches outputs of other maps


def test_mean_pool_and_sensor_dropout_are_off_by_default():
    model = NanoHAR(6, 12, 150, **BASE)
    assert count_parameters(model) == 656 and isinstance(model.sensor_dropout, nn.Identity)
    assert model.classifier.in_features == 24


def test_mean_pool_doubles_only_the_classifier_input():
    assert count_parameters(NanoHAR(6, 12, 150, mean_pool=True, **BASE)) == 944
    assert NanoHAR(6, 12, 150, mean_pool=True, **BASE).classifier.in_features == 48


def test_mean_pool_uses_sustained_level_not_only_the_peak():
    model = NanoHAR(6, 12, 150, mean_pool=True, **BASE).eval()
    fused = torch.zeros(1, 24, 19, 1)
    fused[:, :, 3] = 2.0                                     # a brief peak
    sustained = torch.ones(1, 24, 19, 1) * 2.0               # the same peak, held
    model.encoder, model.fusion = nn.Identity(), nn.Identity()
    model.dropout = nn.Identity()
    model.n_channels = 1
    a, b = model.features(fused), model.features(sustained)
    assert torch.allclose(a[:, :24], b[:, :24])              # max cannot tell them apart
    assert not torch.allclose(a[:, 24:], b[:, 24:])          # mean can


def test_sensor_dropout_removes_whole_sensors_only_in_training():
    drop = SensorDropout(0.5)
    h = torch.ones(32, 8, 19, 6)
    drop.train()
    out = drop(h)
    per_sensor = (out != 0).reshape(32, -1, 6).float().mean(1)
    assert set(per_sensor.unique().tolist()) <= {0.0, 1.0} and per_sensor.sum() < 32 * 6
    drop.eval()
    assert torch.equal(drop(h), h)


def test_attention_and_mean_pool_cannot_be_combined():
    with pytest.raises(ValueError):
        NanoHARConfig(attention_pool=True, mean_pool=True)
    with pytest.raises(ValueError):
        NanoHARConfig(sensor_dropout=1.0)


def test_map_mixing_is_off_by_default_and_keeps_the_checkpoint_keys():
    plain = NanoHAR(6, 12, 150, **BASE)
    assert not plain.config.map_mixing and not hasattr(plain.fusion, "mix")
    mixed = NanoHAR(6, 12, 150, map_mixing=True, **BASE)
    assert set(mixed.state_dict()) - set(plain.state_dict()) == {"fusion.mix.weight"}


def test_map_mixing_has_one_matrix_per_virtual_sensor():
    assert count_parameters(NanoHAR(6, 12, 150, map_mixing=True, **BASE)) == 848
    assert SensorFusion(8, 6, 3, map_mixing=True).mix.weight.numel() == 8 * 8 * 3


def test_map_mixing_with_identity_equals_the_plain_fusion_reordered():
    mixed, plain = SensorFusion(8, 6, 3, map_mixing=True).eval(), SensorFusion(8, 6, 3).eval()
    plain.conv.weight.data.copy_(mixed.conv.weight.data)
    mixed.mix.weight.data.zero_()
    for slot in range(3):
        mixed.mix.weight.data[slot * 8:(slot + 1) * 8, :, 0, 0] = torch.eye(8)
    h = torch.randn(2, 8, 19, 6)
    with torch.no_grad():
        by_map = plain.conv(h)
        ordered = by_map.squeeze(-1).view(2, 8, 3, 19).permute(0, 2, 1, 3).flatten(1, 2).unsqueeze(-1)
        assert torch.allclose(mixed.bn(mixed.mix(ordered)), mixed(h))
        assert torch.allclose(mixed.mix(ordered), ordered)


def test_map_mixing_lets_one_map_affect_other_maps_outputs():
    fusion = SensorFusion(8, 6, 3, map_mixing=True).eval()
    h = torch.randn(1, 8, 19, 6)
    altered = h.clone()
    altered[:, 2] += 1.0
    with torch.no_grad():
        changed = (fusion(altered) - fusion(h)).abs().flatten(2).sum(-1).squeeze(0)
    assert (changed > 0).sum() == 24      # every output sees map 2


def test_map_mixing_and_separable_fusion_cannot_be_combined():
    with pytest.raises(ValueError):
        NanoHARConfig(map_mixing=True, separable_fusion=True)


def test_mix_residual_adds_no_parameters_and_keeps_the_short_view():
    single = {"n_mix": 3, "multi_scale": False}
    plain, short = NanoHAR(6, 12, 150, **single), NanoHAR(6, 12, 150, mix_residual=True, **single)
    assert count_parameters(plain) == count_parameters(short) == 864
    assert set(plain.state_dict()) == set(short.state_dict())
    assert NanoHAR(6, 12, 150).config.mix_residual is False
    block = short.encoder[-1]
    x = torch.randn(2, 8, 19, 6)
    with torch.no_grad():
        for p in block.parameters():
            p.zero_()
        block.eval()
        assert torch.allclose(block(x), x)  # a block that learns nothing passes its input through


def test_identity_shortcut_rejects_strided_blocks():
    from micro_har.layers import DWSep
    with pytest.raises(ValueError):
        DWSep(8, 8, stride=2, identity=True)


def test_multi_scale_is_on_by_default_and_only_grows_the_classifier():
    plain, both = NanoHAR(6, 12, 150, n_mix=3, multi_scale=False), NanoHAR(6, 12, 150)
    assert both.config.multi_scale and both.config.n_mix == 3
    assert {k.split(".")[0] for k in set(both.state_dict()) - set(plain.state_dict())} == {"long_bn"}
    assert both.classifier.in_features == 2 * plain.classifier.in_features == 48
    assert count_parameters(both) == count_parameters(plain) + 24 * 12


def test_multi_scale_pools_the_short_view_from_before_the_extra_blocks():
    model = NanoHAR(6, 12, 150, n_mix=3, multi_scale=True).eval()
    x = torch.randn(2, 150, 6)
    with torch.no_grad():
        short = x.unsqueeze(1)
        for block in list(model.encoder)[: model.n_short]:
            short = block(short)
        expected = model.fusion(short).amax(dim=2).flatten(1)
        assert torch.allclose(model.features(x)[:, :24], expected, atol=1e-6)


def test_multi_scale_needs_extra_blocks_and_max_pooling():
    for bad in ({"multi_scale": True, "n_mix": 1}, {"multi_scale": True, "n_mix": 2, "mean_pool": True}):
        with pytest.raises(ValueError):
            NanoHARConfig(**bad)


@pytest.mark.parametrize("fusion", [{}, {"separable_fusion": True}, {"map_mixing": True}])
def test_multi_scale_keeps_separate_batchnorm_statistics_per_view(fusion):
    # The two views differ in scale; a shared running average fits neither at test time. With separate
    # statistics, each view is still close to unit variance in eval mode, as it was in training.
    torch.manual_seed(0)
    model = NanoHAR(6, 12, 150, n_mix=3, multi_scale=True, dropout=0.0, **fusion)
    model.train()
    with torch.no_grad():
        for _ in range(200):
            model(torch.randn(64, 150, 6))
    model.eval()
    with torch.no_grad():
        h = torch.randn(256, 150, 6).unsqueeze(1)
        for i, block in enumerate(model.encoder):
            h = block(h)
            if i == model.n_short - 1:
                short = h
        views = {"short": model.fusion(short), "long": model.long_bn(model.fusion.project(h))}
    for name, v in views.items():
        assert 0.5 < v.var(dim=(0, 2, 3)).median() < 2.0, name


def test_view_pool_mixed_uses_the_long_views_mean():
    """Same weights: "mixed" changes only how the long view is pooled, and a constant long view pools the same."""
    torch.manual_seed(0)
    a = NanoHAR(6, 12, 150).eval()
    b = NanoHAR(6, 12, 150, view_pool="mixed").eval()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 150, 6)
    fa, fb = a.features(x), b.features(x)
    half = fa.shape[1] // 2
    assert torch.allclose(fa[:, :half], fb[:, :half])
    assert (fa[:, half:] >= fb[:, half:] - 1e-6).all()   # max >= mean
    assert not torch.allclose(fa[:, half:], fb[:, half:])


def test_new_options_keep_the_parameter_count():
    base = count_parameters(NanoHAR(9, 6, 150))
    for o in ({"view_pool": "mixed"}, {"view_pool": "mean"}, {"dropout_site": "pooled"}):
        assert count_parameters(NanoHAR(9, 6, 150, **o)) == base


def test_fusion_scale_widens_fusion():
    assert NanoHAR(45, 19, 75, fusion_scale=2.0).config.virtual_sensors == 2 * NanoHAR(45, 19, 75).config.virtual_sensors


def test_early_short_takes_the_short_view_at_quarter_resolution():
    model = NanoHAR(9, 6, 150, early_short=True).eval()
    seen = {}
    model.fusion.register_forward_hook(lambda m, i, o: seen.update(short=i[0].shape[2]))  # returns None
    with torch.no_grad():
        model(torch.randn(2, 150, 9))
    assert seen["short"] == 38                       # 150 -> 75 -> 38 after the two stems
    assert count_parameters(model) == count_parameters(NanoHAR(9, 6, 150))   # same weights, other tap


def _counted_macs(model: nn.Module, T: int, D: int) -> int:
    total = [0]

    def hook(mod, i, o):
        if isinstance(mod, nn.Conv2d):
            total[0] += o.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):  # once per position (the input projection runs at every time step)
            total[0] += o.numel() // mod.out_features * mod.in_features * mod.out_features

    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(torch.randn(1, T, D))
    for h in hooks:
        h.remove()
    return total[0]


@pytest.mark.parametrize("overrides", [{}, {"early_short": True}, {"early_short": True, "n_strides": 4},
                                       {"n_strides": 2}, {"map_mixing": True}, {"separable_fusion": True},
                                       {"n_strides": 2, "dilate": True},
                                       {"n_strides": 2, "dilate": True, "short_after": 1}, {"short_after": 1},
                                       {"fine_blocks": 1}, {"fine_blocks": 1, "fine_mix": True},
                                       {"fine_blocks": 2, "n_strides": 4}, {"input_proj": 16}])
@pytest.mark.parametrize("T,D,C", [(150, 9, 6), (300, 52, 13), (60, 42, 11), (101, 7, 5)])
def test_cost_model_macs_match_the_layers(T, D, C, overrides):
    assert _counted_macs(NanoHAR(D, C, T, **overrides), T, D) == nano_har(T, D, C, **overrides).macs


def _receptive_field(model: NanoHAR, T: int, D: int, blocks: int | None = None) -> int:
    """Input time steps that reach the middle output step of the encoder.

    Gradients over several random inputs, so a ReLU that happens to be off at an edge cannot hide a step.
    """
    model.eval()
    torch.manual_seed(0)
    x = torch.randn(8, T, D, requires_grad=True)
    h = x.unsqueeze(1)
    for block in list(model.encoder)[:blocks]:
        h = block(h)
    h[:, :, h.shape[2] // 2, 0].sum().backward()
    reached = (x.grad[:, :, 0].abs().sum(0) > 0).nonzero().flatten()
    return int(reached.max() - reached.min() + 1)


def test_dilation_restores_the_receptive_field_at_quarter_resolution():
    torch.manual_seed(0)
    assert _receptive_field(NanoHAR(9, 6, 300, n_strides=2), 300, 9) == 45
    assert _receptive_field(NanoHAR(9, 6, 300, n_strides=2, dilate=True), 300, 9) == 109
    assert _receptive_field(NanoHAR(9, 6, 300, n_strides=3), 300, 9) == 93


def test_dilation_changes_neither_parameters_nor_macs():
    for o in ({}, {"n_strides": 2}):
        assert count_parameters(NanoHAR(9, 6, 150, dilate=True, **o)) == count_parameters(NanoHAR(9, 6, 150, **o))
        assert nano_har(150, 9, 6, dilate=True, **o).macs == nano_har(150, 9, 6, **o).macs


def test_short_after_moves_only_the_short_view():
    torch.manual_seed(0)
    model = NanoHAR(9, 6, 300, n_strides=2, dilate=True, short_after=1)
    assert model.n_short == 3
    assert _receptive_field(model, 300, 9, blocks=model.n_short) == 45          # short view: 0.9 s at 50 Hz
    assert _receptive_field(model, 300, 9) == 109                               # long view unchanged
    base = NanoHAR(9, 6, 300, n_strides=2, dilate=True)
    assert _receptive_field(base, 300, 9, blocks=base.n_short) == 13
    assert count_parameters(model) == count_parameters(base)
    assert nano_har(300, 9, 6, n_strides=2, dilate=True, short_after=1).macs == nano_har(300, 9, 6, n_strides=2, dilate=True).macs


def test_short_after_needs_a_block_between_the_views():
    with pytest.raises(ValueError):
        NanoHARConfig(short_after=2)           # n_mix=3 has only 2 extra blocks
    with pytest.raises(ValueError):
        NanoHARConfig(short_after=1, early_short=True)


def test_fine_blocks_process_at_quarter_resolution_and_keep_the_views():
    torch.manual_seed(0)
    base = NanoHAR(9, 6, 150)
    for mix in (False, True):
        model = NanoHAR(9, 6, 150, fine_blocks=1, fine_mix=mix)
        assert model.n_short == base.n_short + 1
        seen = []
        model.encoder[2].register_forward_hook(lambda m, i, o: seen.append(o.shape[2]))
        with torch.no_grad():
            model.eval()(torch.randn(2, 150, 9))
        assert seen == [38]                                                # T/4, before the third stride
        assert _receptive_field(model, 150, 9, blocks=model.n_short) == 45   # short view 0.9 s
        assert _receptive_field(model, 150, 9) == 109                         # long view 2.2 s
    extra = {False: 5 * 8, True: 5 * 8 + 8 * 8}
    for mix, n in extra.items():
        assert count_parameters(NanoHAR(9, 6, 150, fine_blocks=1, fine_mix=mix)) == count_parameters(base) + n


def test_fine_block_can_pass_its_input_through():
    model = NanoHAR(9, 6, 150, fine_blocks=1).eval()
    with torch.no_grad():
        model.encoder[2].dw.weight.zero_()
        model.encoder[2].bn.bias.fill_(-1.0)     # ReLU(BN(0)) = 0, so the block passes its input through
        h = torch.randn(2, 8, 38, 9)
        assert torch.allclose(model.encoder[2](h), h)


def test_relu_mid_moves_the_relu_and_keeps_the_cost():
    torch.manual_seed(0)
    model = NanoHAR(9, 6, 150, relu_mid=True).eval()
    block = model.encoder[2]                                              # strided mixing block
    assert block.dw_bn is not None
    with torch.no_grad():
        out = block(torch.randn(2, 8, 38, 9))
    assert (out < 0).any()                                                # signed output: no ReLU at the end
    base = NanoHAR(9, 6, 150)
    assert count_parameters(model) == count_parameters(base)              # the extra BN folds away
    assert _counted_macs(model, 150, 9) == _counted_macs(base, 150, 9)
    assert count_parameters(model, include_bn=True) > count_parameters(base, include_bn=True)


def test_stem_shortcuts_can_be_dropped_one_at_a_time():
    base = NanoHAR(9, 6, 150)
    assert base.encoder[0].shortcut is not None and base.encoder[1].shortcut is not None
    one = NanoHAR(9, 6, 150, stem_shortcuts="stem2")
    assert one.encoder[0].shortcut is None and one.encoder[1].shortcut is not None
    assert count_parameters(base) - count_parameters(one) == 4                  # 1 -> 4 maps, 1x1
    none = NanoHAR(9, 6, 150, stem_shortcuts="none")
    assert count_parameters(none) == count_parameters(NanoHAR(9, 6, 150, residual=False))
    with pytest.raises(ValueError):
        NanoHARConfig(residual=False, stem_shortcuts="stem1")
    with pytest.raises(ValueError):
        NanoHARConfig(stem_shortcuts="first")


def test_stem_activation_options():
    torch.manual_seed(0)
    linear = NanoHAR(9, 6, 150, stem1_linear=True, residual=False).eval()
    assert isinstance(linear.encoder[0].act, nn.Identity)
    with torch.no_grad():
        assert (linear.encoder[0](torch.randn(2, 1, 150, 9)) < 0).any()           # signed stem 1 output
    leaky = NanoHAR(9, 6, 150, stem_act="leaky")
    assert isinstance(leaky.encoder[0].act, nn.LeakyReLU) and isinstance(leaky.encoder[1].act, nn.LeakyReLU)
    assert isinstance(leaky.encoder[2].act, nn.ReLU)                            # mixing blocks keep ReLU
    assert count_parameters(leaky) == count_parameters(NanoHAR(9, 6, 150))
    with pytest.raises(ValueError):
        NanoHARConfig(stem_act="gelu")


def test_fine_mix_needs_fine_blocks():
    with pytest.raises(ValueError):
        NanoHARConfig(fine_mix=True)


@pytest.mark.parametrize("C,r_now,r_capped", [(3, 2, 2), (6, 3, 3), (9, 4, 4), (18, 6, 4), (23, 7, 4), (45, 9, 4), (52, 10, 4)])
def test_max_fused_caps_virtual_sensors_only_on_many_channels(C, r_now, r_capped):
    assert NanoHARConfig().resolve(150, C).virtual_sensors == r_now
    assert NanoHARConfig(max_fused=32.0).resolve(150, C).virtual_sensors == r_capped


def test_max_fused_must_leave_one_virtual_sensor():
    with pytest.raises(ValueError):
        NanoHARConfig(max_fused=4.0)


def test_input_proj_mixes_many_channels_and_leaves_few_alone():
    model = NanoHAR(52, 13, 300, input_proj=16, fusion_rule="pow2", residual=False, stem1_linear=True).eval()
    assert model.n_encoded == 16 and model.input_proj.weight.shape == (16, 52)
    assert model.fusion is not None and model.config.virtual_sensors == 4   # r from the 16 projected channels
    with torch.no_grad():
        assert model(torch.randn(2, 300, 52)).shape == (2, 13)
    torch.manual_seed(0)
    a = NanoHAR(9, 6, 150, input_proj=16)
    torch.manual_seed(0)
    b = NanoHAR(9, 6, 150)
    assert isinstance(a.input_proj, nn.Identity) and count_parameters(a) == count_parameters(b)
    x = torch.randn(2, 150, 9)
    with torch.no_grad():
        assert torch.equal(a.eval()(x), b.eval()(x))
    with pytest.raises(ValueError):
        NanoHAR(52, 13, 300, input_proj=-1)


def test_attention_view_adds_one_score_per_fused_feature():
    torch.manual_seed(0)
    base = NanoHAR(52, 13, 300, residual=False, stem1_linear=True, fusion_rule="pow2")
    att = NanoHAR(52, 13, 300, residual=False, stem1_linear=True, fusion_rule="pow2", view_pool="attention")
    assert count_parameters(att) - count_parameters(base) == att.config.width * att.config.virtual_sensors
    t = 19  # long view length at T = 300 with 4 strides
    extra = 2 * att.config.width * att.config.virtual_sensors * t  # score + weighted sum (cost model convention)
    assert _counted_macs(att, 300, 52) + extra // 2 == nano_har(300, 52, 13, residual=False, stem1_linear=True,
                                                                  fusion_rule="pow2", view_pool="attention").macs
