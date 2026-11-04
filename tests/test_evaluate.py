"""Pooled macro-F1, the paired bootstrap, and subject-held-out validation (no torch or dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from nano_har.evaluate import macro_f1, paired_bootstrap


def test_pooled_f1_penalizes_false_positives_on_a_class_a_subject_lacks():
    # Subject 1 never does class 1 but is predicted as it once.
    s1 = np.array([[3, 1], [0, 0]])
    s2 = np.array([[0, 0], [0, 4]])
    assert macro_f1(s1) == pytest.approx(6 / 7)      # per subject, class 1 is simply left out
    assert macro_f1(s1 + s2) == pytest.approx((6 / 7 + 8 / 9) / 2)


def test_pooled_counts_small_subject_by_its_windows():
    big = np.array([[100, 0], [0, 100]])
    small = np.array([[0, 0], [1, 0]])
    assert macro_f1(big + small) > 0.99
    assert macro_f1(small) == 0.0


def test_bootstrap_is_paired_and_finds_a_consistent_winner():
    rng = np.random.default_rng(0)
    a, b = {}, {}
    for s in range(8):
        n = int(rng.integers(50, 150))  # subjects differ, but b is always 10 windows better per class
        a[str(s)] = np.array([[n, 20], [20, n]])
        b[str(s)] = np.array([[n + 10, 10], [10, n + 10]])
    diff = paired_bootstrap([a], [b], n_boot=500)
    assert (diff > 0).all()
    same = paired_bootstrap([a], [a], n_boot=50)
    assert (same == 0).all()


def test_bootstrap_rejects_mismatched_subjects():
    cm = np.eye(2, dtype=int)
    with pytest.raises(ValueError):
        paired_bootstrap([{"0": cm}], [{"1": cm}], n_boot=1)


def test_subject_val_split_keeps_test_and_separates_subjects():
    pytest.importorskip("whar_datasets")
    from types import SimpleNamespace

    from nano_har.data import _window_subjects, subject_val_split

    sessions = pd.DataFrame({"session_id": range(8), "subject_id": [0, 0, 1, 1, 2, 2, 3, 4],
                             "activity_id": [0, 1, 0, 1, 0, 2, 0, 0]})
    windows = pd.DataFrame({"session_id": list(range(8)) * 5})
    test = windows.index[windows.session_id.isin([0, 1])].tolist()
    old = SimpleNamespace(identifier="f", test_indices=test)
    new = subject_val_split(old, windows, sessions, 1, seed=0)
    assert new.test_indices == test
    assert len(new.train_indices) + len(new.val_indices) + len(test) == len(windows)
    val = set(_window_subjects(new.val_indices, windows, sessions))
    train = set(_window_subjects(new.train_indices, windows, sessions))
    assert len(val) == 1 and val.isdisjoint(train) and 0 not in val | train
    assert val <= {1, 2}  # the subjects with two activities
