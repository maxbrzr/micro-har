"""CNN-HAR (Yang et al., IJCAI 2015), ported as in har-benchmarking.

PyTorch port of https://github.com/jianboyang/CNNHAR (fcnn.m). Adaptive temporal pooling replaces
the reference's fixed-window size, so any window length works.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNHARModel(nn.Module):
    """
    PyTorch port of the CNNHAR (MatConvNet) architecture from:
    https://github.com/jianboyang/CNNHAR (fcnn.m)
    """

    def __init__(self, num_sensors: int, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 50, kernel_size=(5, 1), stride=(1, 1), padding=0)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=(4, 1), stride=(2, 1), padding=0)
        self.norm1 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)

        self.conv2 = nn.Conv2d(50, 40, kernel_size=(5, 1), stride=(1, 1), padding=0)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=(4, 1), stride=(2, 1), padding=0)
        self.norm2 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)

        self.conv3 = nn.Conv2d(40, 20, kernel_size=(3, 1), stride=(1, 1), padding=0)
        self.relu3 = nn.ReLU(inplace=True)
        self.norm3 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)

        # Fuse across all sensor channels (width dimension).
        self.conv4 = nn.Conv2d(20, 400, kernel_size=(1, num_sensors), stride=(1, 1), padding=0)
        self.relu4 = nn.ReLU(inplace=True)
        self.norm4 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)

        # Reference model expects final spatial size 1x1 for classification.
        # Keep compatibility with variable window lengths in this benchmark.
        self.temporal_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Conv2d(400, num_classes, kernel_size=(1, 1), stride=(1, 1), padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.norm1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.norm2(x)

        x = self.conv3(x)
        x = self.relu3(x)
        x = self.norm3(x)

        x = self.conv4(x)
        x = self.relu4(x)
        x = self.norm4(x)

        x = self.temporal_pool(x)
        x = self.classifier(x)
        return x.squeeze(-1).squeeze(-1)


class CNNHAR(nn.Module):
    """CNN-HAR classifier. Input (B, T, D); output logits (B, n_classes)."""

    def __init__(self, n_channels: int, n_classes: int) -> None:
        super().__init__()
        self.model = CNNHARModel(num_sensors=n_channels, num_classes=n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.unsqueeze(1))
