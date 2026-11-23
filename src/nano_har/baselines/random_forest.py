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

    def get_extra_state(self) -> dict[str, torch.Tensor]:
        """The fitted trees as flat node arrays, so a run's checkpoint holds the forest for the MCU export."""
        return flat_forest(self.forest) if hasattr(self.forest, "estimators_") else {}

    def set_extra_state(self, state: dict[str, torch.Tensor]) -> None:
        self.flat = state  # read by predict_flat and the MCU export; the sklearn object is not rebuilt


def flat_forest(forest) -> dict[str, torch.Tensor]:
    """All trees in one set of node arrays with tree-local child indices (-1 at leaves), as the device stores them.

    roots: first node of each tree. feature/threshold: the split (feature -2 at leaves). value: class probabilities
    of each node over `classes` (the labels seen in training), averaged over trees for the prediction.
    """
    roots, feature, threshold, left, right, value, count = [], [], [], [], [], [], 0
    for tree in forest.estimators_:
        t = tree.tree_
        roots.append(count)
        feature.append(t.feature); threshold.append(t.threshold)
        left.append(t.children_left); right.append(t.children_right)
        v = t.value[:, 0, :]
        value.append(v / np.clip(v.sum(1, keepdims=True), 1e-12, None))
        count += t.node_count
    cat = lambda xs, dtype: torch.as_tensor(np.concatenate(xs).astype(dtype))  # noqa: E731
    return {"roots": torch.as_tensor(np.asarray(roots, dtype=np.int32)), "feature": cat(feature, np.int32),
            "threshold": cat(threshold, np.float32), "left": cat(left, np.int32), "right": cat(right, np.int32),
            "value": cat(value, np.float32), "classes": torch.as_tensor(forest.classes_.astype(np.int64))}


def predict_flat(flat: dict[str, torch.Tensor], features: np.ndarray) -> np.ndarray:
    """Reference for the device: walk every tree on float32 features, average the leaf probabilities, take argmax."""
    roots, feat, thr = flat["roots"].numpy(), flat["feature"].numpy(), flat["threshold"].numpy()
    left, right, value = flat["left"].numpy(), flat["right"].numpy(), flat["value"].numpy()
    x = np.asarray(features, dtype=np.float32)
    out = np.zeros((len(x), value.shape[1]))
    for i, row in enumerate(x):
        for root in roots:
            node = 0
            while left[root + node] >= 0:
                node = left[root + node] if row[feat[root + node]] <= thr[root + node] else right[root + node]
            out[i] += value[root + node]
    return flat["classes"].numpy()[out.argmax(1)]


LEAF_SCALE = 255  # leaf probabilities on the device: uint8, p * 255 rounded (the forest's counterpart of int8 weights)


def quantize_leaves(value: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(value, dtype=np.float64) * LEAF_SCALE).astype(np.uint8)


def predict_flat_batch(flat: dict[str, torch.Tensor], features: np.ndarray, quantized: bool = False) -> np.ndarray:
    """predict_flat for many windows at once, tree by tree. quantized: sum uint8 leaf probabilities as integers, as
    the device does (argmax ties go to the first class, as numpy's argmax and the firmware's strict > do)."""
    roots, feat, thr = flat["roots"].numpy(), flat["feature"].numpy(), flat["threshold"].numpy()
    left, right = flat["left"].numpy(), flat["right"].numpy()
    value = quantize_leaves(flat["value"].numpy()).astype(np.int64) if quantized else flat["value"].numpy().astype(np.float64)
    x = np.asarray(features, dtype=np.float32)
    rows = np.arange(len(x))
    out = np.zeros((len(x), value.shape[1]), dtype=value.dtype)
    for root in roots:
        node = np.full(len(x), root)
        inner = left[node] >= 0
        while inner.any():
            go_left = x[rows, np.where(inner, feat[node], 0)] <= thr[node]
            node = np.where(inner, np.where(go_left, root + left[node], root + right[node]), node)
            inner = left[node] >= 0
        out += value[node]
    return flat["classes"].numpy()[out.argmax(1)]
