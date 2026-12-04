"""MicroHAR in the deployment layout of the paper (Sec. 4.7), as a PyTorch module that litert-torch converts.

The trained network is unchanged; only BatchNorm is folded into the preceding convolution and every depthwise
convolution runs on the folded view. In NCHW, an unfolded activation is (B, c, t, D); its folded view is
(B, D * c, t, 1) with channel d * c + j. In TFLite's NHWC both are the same memory, (t, D, c) and (t, 1, D * c),
so the switch between them is a reshape (verified on the exported operator list, see run.py).

    unfolded (B, c, t, D): 1x1 map mixing, sensor fusion (1 x D, multiplier r)
    folded (B, D*c, t, 1): Stem 1 (depthwise, multiplier c1 over the D input channels), all depthwise convolutions

Pooling is a max pool over the whole view (MAX_POOL_2D), as in the deployment layout. For the ablations, the model
may have one view (multi_scale=False: the short view alone with n_mix=1, the long view alone otherwise) or attention
pooling on the long view (view_pool="attention"), or mean pooling of both views (view_pool="mean", AVERAGE_POOL_2D): a 1x1 score conv, SOFTMAX over time, and the weighted sum as one
BATCH_MATMUL (1 x t) x (t x g), which has a CMSIS-NN kernel (findings 10.3).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from micro_har.layers import FullMix
from micro_har.model import NanoHAR


def _bn(bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return scale, bn.bias - bn.running_mean * scale


def _conv(weight: torch.Tensor, bias: torch.Tensor, stride: int = 1, groups: int = 1, pad: int = 0) -> nn.Conv2d:
    out_c, in_per_group, kh, kw = weight.shape
    conv = nn.Conv2d(in_per_group * groups, out_c, (kh, kw), (stride, 1), (pad, 0), groups=groups)
    conv.weight.data.copy_(weight)
    conv.bias.data.copy_(bias)
    return conv


class MicroHARDeploy(nn.Module):
    """Deployment form of a MicroHAR (NanoHAR with residual=False, stem1_linear=True, multi_scale) in eval mode."""

    def __init__(self, model: NanoHAR):
        super().__init__()
        cfg = model.config
        unsupported = dict(fine_blocks=0, mix_residual=False, relu_mid=False, dilate=False, map_mixing=False,
                           separable_fusion=False, attention_pool=False, mean_pool=False,
                           early_short=False, head_hidden=0,
                           input_proj=0)
        for name, value in unsupported.items():
            if getattr(cfg, name) != value:
                raise NotImplementedError(f"{name}={getattr(cfg, name)} has no deployment form here")
        if cfg.view_pool not in ("max", "mean", "attention"):
            raise NotImplementedError(f"view_pool={cfg.view_pool} has no deployment form here")
        if cfg.stem_shortcut(1) or cfg.stem_shortcut(2) or (not cfg.stem1_linear and cfg.stem_act != "relu"):
            raise NotImplementedError("MicroHAR has no stem shortcuts, and Stem 1 is linear or followed by a ReLU")
        model = model.eval()
        D, k = model.n_channels, cfg.kernel
        self.D, self.n_short, self.multi_scale = D, model.n_short, cfg.multi_scale
        self.stem1_relu = not cfg.stem1_linear  # ablation: the ReLU fuses into the Stem 1 convolution
        self.mean = cfg.view_pool == "mean"
        with torch.no_grad():
            stem = model.encoder[0]
            s, b = _bn(stem.bn)
            w = stem.conv.weight * s[:, None, None, None]                       # (c1, 1, k, 1)
            self.stem1 = _conv(w.repeat(D, 1, 1, 1), b.repeat(D), stride=2, groups=D, pad=k // 2)
            # Mixing blocks: depthwise-separable (depthwise on the folded view, 1x1 on the unfolded one), or, for the
            # full_mix ablation, one full (k x 1) convolution on the unfolded view, shared by all sensor channels.
            self.dw, self.pw, self.full, self.kinds, self.maps = (nn.ModuleList(), nn.ModuleList(), nn.ModuleList(),
                                                                  [], [])
            for block in model.encoder[1:]:
                if isinstance(block, FullMix):
                    if block.identity:
                        raise NotImplementedError("full mixing blocks with an identity shortcut")
                    s, b = _bn(block.bn)
                    self.full.append(_conv(block.conv.weight * s[:, None, None, None], b,
                                           stride=block.conv.stride[0], pad=k // 2))
                    self.kinds.append("full")
                    self.maps.append(block.conv.in_channels)
                    continue
                c_in = block.dw.in_channels
                self.dw.append(_conv(block.dw.weight.repeat(D, 1, 1, 1), torch.zeros(D * c_in),
                                     stride=block.dw.stride[0], groups=D * c_in, pad=k // 2))
                s, b = _bn(block.bn)
                self.pw.append(_conv(block.pw.weight * s[:, None, None, None], b))
                self.kinds.append("sep")
                self.maps.append(c_in)
            fusion = model.fusion
            c2 = fusion.conv.in_channels
            self.views = nn.ModuleList()
            for bn in (fusion.bn, model.long_bn) if cfg.multi_scale else (fusion.bn,):
                s, b = _bn(bn)
                self.views.append(_conv(fusion.conv.weight * s[:, None, None, None], b, groups=c2))
            self.score = None
            if cfg.view_pool == "attention":
                self.score = nn.Conv2d(model.long_attention.score.in_channels, 1, 1, bias=False)
                self.score.weight.data.copy_(model.long_attention.score.weight)
            self.classifier = nn.Linear(model.classifier.in_features, model.classifier.out_features)
            self.classifier.load_state_dict(model.classifier.state_dict())

    def fold(self, h: torch.Tensor) -> torch.Tensor:
        """(B, c, t, D) -> (B, D * c, t, 1): channel d * c + j, the same NHWC memory."""
        B, c, t, D = h.shape
        return h.permute(0, 3, 1, 2).reshape(B, D * c, t, 1)

    def unfold(self, h: torch.Tensor, c: int) -> torch.Tensor:
        B, _, t, _ = h.shape
        return h.reshape(B, self.D, c, t).permute(0, 2, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem1(x.transpose(1, 2).unsqueeze(-1))                     # (B, T, D) -> folded (B, D*c1, T/2, 1)
        if self.stem1_relu:
            h = torch.relu(h)
        pooled, folded, sep, full = [], True, iter(zip(self.dw, self.pw)), iter(self.full)
        for i, (kind, c) in enumerate(zip(self.kinds, self.maps)):
            if kind == "sep":
                dw, pw = next(sep)
                h = torch.relu(pw(self.unfold(dw(h if folded else self.fold(h)), c)))  # unfolded (B, c2, t, D)
            else:
                h = torch.relu(next(full)(self.unfold(h, c) if folded else h))       # unfolded (B, c2, t, D)
            folded = False
            if self.multi_scale and i + 2 == self.n_short:  # encoder blocks so far: stem 1 + i + 1
                pooled.append(self.pool(self.views[0](h)))
        long = self.views[-1](h)
        pooled.append(self.attend(long) if self.score is not None else self.pool(long))
        return self.classifier(torch.cat(pooled, dim=1))

    def attend(self, v: torch.Tensor) -> torch.Tensor:
        """Softmax-weighted sum over time of (B, g, t, 1) as one matmul; (B, t, g) is v's NHWC memory."""
        B, g, t, _ = v.shape
        w = torch.softmax(self.score(v).reshape(B, 1, t), dim=-1)
        return torch.matmul(w, v.permute(0, 2, 3, 1).reshape(B, t, g)).flatten(1)

    def pool(self, v: torch.Tensor) -> torch.Tensor:
        """Global max (or mean, for the ablation) over time as one pooling over the whole view."""
        pool = nn.functional.avg_pool2d if self.mean else nn.functional.max_pool2d
        return pool(v, (v.shape[2], 1)).flatten(1)
