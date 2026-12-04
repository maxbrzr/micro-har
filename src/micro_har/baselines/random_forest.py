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


# Int8 post-training quantization of the forest with the recipe of the networks (AI Edge Quantizer static int8, see
# mcu/ptq/worker.py), so that both are compared at the same precision:
#   input       the float window is quantized to int8 per tensor, as the networks' first QUANTIZE op does
#               (asymmetric, range from calibration windows including 0, scale = range / 255, round half away)
#   features    computed from the int8 window in integer arithmetic (int32/int64 accumulators, integer sqrt), as an
#               int8 layer accumulates, then requantized to int8 with a fixed-point multiplier and shift per feature
#   thresholds  int8 in the scale of their feature, so each split compares int8 with int8. One scale per feature,
#               not per tensor: the ten statistics differ by orders of magnitude, like the output channels of a layer
#   leaves      uint8 probabilities (quantize_leaves), votes summed as integers
# Calibration: the same training windows of the fold as the networks (mcu/ptq/run.py).


def affine_params(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AI Edge Quantizer's asymmetric int8 rule (tensor_zp_scale_from_min_max): the range includes 0."""
    lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)
    scale = np.maximum(hi - lo, 1e-9) / 255.0
    return scale.astype(np.float32), np.rint(-128 - lo / scale).astype(np.int32)


def quantize_input(x: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """TFLite QUANTIZE: round(x / scale) half away from zero in float32, plus zero point, saturated to int8."""
    v = (np.asarray(x, dtype=np.float32) / np.float32(scale)).astype(np.float64)  # float32 quotient, as on the device
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)  # exact in float64, so it equals C's roundf of the float32 quotient
    return np.clip(q + zero_point, -128, 127).astype(np.int8)


def isqrt(n: np.ndarray) -> np.ndarray:
    """floor(sqrt(n)) for non-negative int64, exact (float estimate, then corrected)."""
    n = np.asarray(n, dtype=np.int64)
    r = np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)
    r -= (r * r > n)
    r += ((r + 1) * (r + 1) <= n)
    return r


def integer_features(q: np.ndarray, zero_point: int) -> np.ndarray:
    """The ten minimal features of int8 windows (N, T, D) as integers N_f, channel-major like minimal_features.

    With v = q - zero_point (the window in units of the input scale s), the real feature is N_f * feature_factors:
    sum S, median as the sum of the two middle values, mean S (factor 1/T), length T, std isqrt(T*Q - S^2) (1/T),
    variance round((T*Q - S^2) / T) (s/T, times s), rms isqrt(T*Q) (1/T), max, absolute max, min, with Q = sum v^2.
    """
    v = np.asarray(q, dtype=np.int64) - zero_point
    n, t, d = v.shape
    s, q2 = v.sum(1), (v * v).sum(1)
    srt = np.sort(v, axis=1)
    spread = t * q2 - s * s
    stats = [s, srt[:, (t - 1) // 2] + srt[:, t // 2], s, np.full_like(s, t), isqrt(spread), (spread + t // 2) // t,
             isqrt(t * q2), v.max(1), np.abs(v).max(1), v.min(1)]
    return np.stack(stats, axis=2).reshape(n, d * len(FEATURES))


def feature_factors(scale: float, t: int, d: int) -> np.ndarray:
    """Real value of one unit of each integer feature (see integer_features)."""
    s = float(scale)
    return np.tile([s, s / 2, s / t, 1.0, s / t, s * s / t, s / t, s, s, s], d)


def quantize_multiplier(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real multipliers as m * 2^-shift with an int32 mantissa in [2^30, 2^31), as TFLite's requantization."""
    mant, exp = np.frexp(np.asarray(m, dtype=np.float64))
    mantissa = np.rint(mant * 2.0 ** 31).astype(np.int64)
    over = mantissa == 2 ** 31
    mantissa[over] //= 2
    exp = exp + over
    shift = (31 - exp).astype(np.int64)
    assert (shift >= 1).all() and (shift <= 62).all(), shift
    return mantissa, shift


def requantize(n: np.ndarray, mantissa: np.ndarray, shift: np.ndarray, zero_point: np.ndarray) -> np.ndarray:
    """int8 feature = sat(round(N * mantissa / 2^shift) + zero point), rounding half up, in int64."""
    p = np.asarray(n, dtype=np.int64) * mantissa
    return np.clip(((p + (np.int64(1) << (shift - 1))) >> shift) + zero_point, -128, 127).astype(np.int8)


def quantize_forest(flat: dict[str, torch.Tensor], calibration: np.ndarray) -> dict[str, np.ndarray]:
    """Int8 parameters of a forest, calibrated on float windows (N, T, D)."""
    _, t, d = calibration.shape
    in_scale, in_zp = affine_params(np.min(calibration), np.max(calibration))
    in_scale, in_zp = float(in_scale), int(in_zp)
    factors = feature_factors(in_scale, t, d)
    real = integer_features(quantize_input(calibration, in_scale, in_zp), in_zp) * factors
    f_scale, f_zp = affine_params(real.min(0), real.max(0))
    mantissa, shift = quantize_multiplier(factors / f_scale.astype(np.float64))
    feat, thr = flat["feature"].numpy(), flat["threshold"].numpy().astype(np.float64)
    inner = feat >= 0
    f = np.where(inner, feat, 0)
    # q_x <= floor(t / s) + zp splits the int8 grid at floor(t / s) + 0.5, within half a step of the float threshold
    q_thr = np.clip(np.floor(thr / f_scale[f]) + f_zp[f], -128, 127).astype(np.int8)
    return {"input_scale": np.float32(in_scale), "input_zero_point": np.int32(in_zp), "feature_scale": f_scale,
            "feature_zero_point": f_zp, "feature_mantissa": mantissa, "feature_shift": shift,
            "threshold": np.where(inner, q_thr, 0).astype(np.int8), "leaf": quantize_leaves(flat["value"].numpy())}


def int8_features(qp: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Float windows -> int8 features, as the device computes them."""
    zp = int(qp["input_zero_point"])
    n = integer_features(quantize_input(x, float(qp["input_scale"]), zp), zp)
    return requantize(n, qp["feature_mantissa"], qp["feature_shift"], qp["feature_zero_point"])


def predict_int8(flat: dict[str, torch.Tensor], qp: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Int8 forest end to end: float windows in, labels out (int8 features and thresholds, uint8 leaves)."""
    return walk(flat, int8_features(qp, x).astype(np.int32), qp["threshold"].astype(np.int32),
                qp["leaf"].astype(np.int64))


def walk(flat: dict[str, torch.Tensor], x: np.ndarray, threshold: np.ndarray, value: np.ndarray) -> np.ndarray:
    """All trees on a batch of feature rows: go left while x[feature] <= threshold, sum leaf values, argmax."""
    roots, feat = flat["roots"].numpy(), flat["feature"].numpy()
    left, right = flat["left"].numpy(), flat["right"].numpy()
    rows = np.arange(len(x))
    out = np.zeros((len(x), value.shape[1]), dtype=value.dtype)
    for root in roots:
        node = np.full(len(x), root)
        inner = left[node] >= 0
        while inner.any():
            go_left = x[rows, np.where(inner, feat[node], 0)] <= threshold[node]
            node = np.where(inner, np.where(go_left, root + left[node], root + right[node]), node)
            inner = left[node] >= 0
        out += value[node]
    return flat["classes"].numpy()[out.argmax(1)]
