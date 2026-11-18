"""Random forest on per-channel window statistics, the classical baseline of HARena.

HARena (har-benchmarking, src/models_simple/random_forest.py) extracts tsfresh's MinimalFCParameters from every
sensor channel of a window and trains scikit-learn's RandomForestClassifier with 100 trees, maximum depth 8, and at
least 10 windows per leaf. The ten minimal features are simple statistics, so they are computed here directly with
NumPy, in tsfresh's order and with its definitions (population standard deviation and variance), which gives the
same features without the tsfresh dependency and is what an MCU computes on the device. `length` is constant for a
fixed window and is kept only to match the feature set.

`RandomForestHAR` is an nn.Module so the training loop treats it like the networks: `fit` replaces training, and
`forward` returns one-hot scores of the predicted class, so evaluation and confusion matrices work unchanged.
It has no trainable parameters; its size on the device is the number of tree nodes (`n_nodes`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FEATURES = ("sum_values", "median", "mean", "length", "standard_deviation", "variance", "root_mean_square",
            "maximum", "absolute_maximum", "minimum")
FOREST = {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 10}


def minimal_features(x: np.ndarray) -> np.ndarray:
    """tsfresh MinimalFCParameters per channel: (N, T, D) windows -> (N, 10 * D) features, channel-major."""
    x = np.asarray(x, dtype=np.float64)
    n, t, d = x.shape
    stats = [
        x.sum(axis=1),
        np.median(x, axis=1),
        x.mean(axis=1),
        np.full((n, d), float(t)),
        x.std(axis=1),
        x.var(axis=1),
        np.sqrt((x ** 2).mean(axis=1)),
        x.max(axis=1),
        np.abs(x).max(axis=1),
        x.min(axis=1),
    ]
    return np.stack(stats, axis=2).reshape(n, d * len(FEATURES))


class RandomForestHAR(nn.Module):
    """Random forest on minimal per-channel features. Input (B, T, D); output one-hot scores (B, n_classes)."""

    def __init__(self, n_channels: int, n_classes: int, n_timesteps: int, seed: int = 0, n_jobs: int = -1):
        super().__init__()
        self.n_channels, self.n_classes, self.n_timesteps = n_channels, n_classes, n_timesteps
        from sklearn.ensemble import RandomForestClassifier  # only the forest needs scikit-learn

        self.forest = RandomForestClassifier(**FOREST, random_state=seed, n_jobs=n_jobs)

    def fit(self, x: np.ndarray, y: np.ndarray) -> RandomForestHAR:
        self.forest.fit(minimal_features(x), np.asarray(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forest.predict(minimal_features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred = torch.as_tensor(self.predict(x.detach().cpu().numpy()), dtype=torch.long)
        return nn.functional.one_hot(pred, self.n_classes).float().to(x.device)

    @property
    def n_nodes(self) -> int:
        return sum(tree.tree_.node_count for tree in self.forest.estimators_)
