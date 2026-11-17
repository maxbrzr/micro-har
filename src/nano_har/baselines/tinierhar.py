"""TinierHAR (Bian et al., 2025): depthwise-separable conv blocks, a bidirectional GRU, and attention pooling.

Network classes follow https://github.com/zhaxidele/TinierHAR (models/TinierHAR.py) as ported in har-benchmarking
(src/models_old/TinierHAR.py), with its defaults: 4 filters, 4 unstrided blocks, 16 GRU units, dropout 0.3.
Only `TinierHARClassifier` at the bottom is added here.
"""
from __future__ import annotations

import torch
import torch.nn as nn

DEFAULT_CONFIG = {"nb_conv_blocks": 4, "nb_filters": 4, "drop_prob": 0.3, "nb_units_gru": 16}


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        padding = (dilation * (kernel_size - 1) + 1) // 2
        self.depthwise = nn.Conv2d(in_channels, in_channels, (kernel_size, 1), padding=(padding, 0),
                                   dilation=(dilation, 1), groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, (1, 1))

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, use_maxpool=True, shortcut=True):
        super().__init__()
        self.use_maxpool = use_maxpool
        self.shortcut = shortcut
        layers = [DepthwiseSeparableConv(in_channels, out_channels, kernel_size, dilation),
                  nn.BatchNorm2d(out_channels), nn.ReLU()]
        if use_maxpool:
            layers.append(nn.MaxPool2d((2, 1)))
        self.conv = nn.Sequential(*layers)
        self.f_shortcut = self._create_shortcut(in_channels, out_channels)

    def _create_shortcut(self, in_channels, out_channels):
        layers = []
        if in_channels != out_channels:
            layers += [nn.Conv2d(in_channels, out_channels, (1, 1)), nn.BatchNorm2d(out_channels)]
        if self.use_maxpool:
            layers.append(nn.MaxPool2d((2, 1)))
        return nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.f_shortcut(x) if self.shortcut else self.conv(x)


class TinierHARModel(nn.Module):
    def __init__(self, input_shape, nb_classes, config):
        super().__init__()
        self.input_channels = input_shape[3]
        self.seq_length = input_shape[2]
        f, units = config["nb_filters"], config["nb_units_gru"]
        blocks = [ConvBlock(1, f, kernel_size=5, use_maxpool=True),
                  ConvBlock(f, 2 * f, kernel_size=5, use_maxpool=True)]
        blocks += [ConvBlock(2 * f, 2 * f, kernel_size=5, use_maxpool=False) for _ in range(config["nb_conv_blocks"])]
        self.conv_blocks = nn.Sequential(*blocks)
        self.gru = nn.GRU(input_size=2 * f * self.input_channels, hidden_size=units, bidirectional=True,
                          batch_first=True)
        self.attention = nn.Linear(2 * units, 1)
        self.classifier = nn.Sequential(nn.Linear(2 * units, nb_classes))
        self.dropout = nn.Dropout(config["drop_prob"])

    def forward(self, x):
        x = self.conv_blocks(x)
        bsz, channels, tlen, cin = x.shape
        x = x.permute(0, 2, 1, 3).reshape(bsz, tlen, -1)
        x = self.dropout(x)
        x, _ = self.gru(x)
        attn_weights = torch.softmax(self.attention(x), dim=1)
        x = torch.sum(attn_weights * x, dim=1)
        return self.classifier(x)


class TinierHARClassifier(nn.Module):
    """TinierHAR with released defaults. Input (B, T, D); output logits (B, n_classes)."""

    def __init__(self, n_channels, n_classes, n_timesteps):
        super().__init__()
        if n_timesteps < 4:
            raise ValueError(f"TinierHAR needs at least 4 time steps, got {n_timesteps}")
        self.model = TinierHARModel((1, 1, n_timesteps, n_channels), n_classes, dict(DEFAULT_CONFIG))

    def forward(self, x):
        return self.model(x.unsqueeze(1))
