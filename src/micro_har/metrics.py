"""Metrics on confusion matrices cm[true, pred]; the one definition of the reported scores."""
from __future__ import annotations

import numpy as np


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    """F1 of each class; false positives count against a class even where it has no true windows."""
    tp = np.diag(cm)
    return 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)


def macro_f1(cm: np.ndarray) -> float:
    """Average per-class F1 over the classes that occur in cm."""
    return float(per_class_f1(cm)[cm.sum(1) > 0].mean())
