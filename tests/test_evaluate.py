"""Pooled macro-F1, the paired bootstrap, and subject-held-out validation (no torch or dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from micro_har.evaluate import Run, check_comparable, holm, macro_f1, paired_bootstrap, report, two_sided_p
from micro_har.metrics import per_class_f1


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


def test_session_val_split_hits_the_fraction_exactly_and_never_overlaps():
    pytest.importorskip("whar_datasets")
    from types import SimpleNamespace

    from micro_har.data import session_val_split

    sessions = pd.DataFrame({"session_id": range(8), "subject_id": 0, "activity_id": [0, 0, 0, 1, 1, 1, 1, 2]})
    rows = [(s, 75 * k, 75 * k + 150) for s, n in enumerate([20, 20, 20, 3, 1, 2, 2, 1]) for k in range(n)]
    windows = pd.DataFrame(rows, columns=["session_id", "start_index", "end_index"])
    windows = windows.iloc[1:]  # index values need not start at 0
    test = windows.index[windows.session_id == 7].tolist()
    old = SimpleNamespace(identifier="f", train_indices=[i for i in windows.index if i not in test],
                          val_indices=[], test_indices=test)
    new = session_val_split(old, windows, sessions, 0.15, seed=0)
    assert new.test_indices == test
    val, train = windows.loc[new.val_indices], windows.loc[new.train_indices]
    activity = windows.session_id.map(sessions.set_index("session_id").activity_id)
    assert (activity.loc[new.val_indices] == 0).sum() == round(0.15 * 59)
    assert (activity.loc[new.val_indices] == 1).sum() == round(0.15 * 8)
    assert not set(new.val_indices) & set(new.train_indices)
    for s, v in val.groupby("session_id"):
        t = train[train.session_id == s]
        assert not ((t.start_index.to_numpy()[:, None] < v.end_index.to_numpy()[None, :])
                    & (t.end_index.to_numpy()[:, None] > v.start_index.to_numpy()[None, :])).any()
    assert len(new.train_indices) + len(new.val_indices) >= len(old.train_indices) - 2  # at most one lost per cut


def _run(model="a", seed=0, shift=0, **config):
    cms = {str(s): np.array([[20 - shift, shift], [2, 18]]) for s in range(5)}
    return Run(model, seed, {"model": model, "seed": seed, "lr": 0.001, **config}, cms, 100, 0.5)


def test_classes_are_pooled_over_folds_before_averaging():
    fold1 = np.array([[10, 0], [0, 0]])
    fold2 = np.array([[0, 0], [10, 0]])
    assert per_class_f1(fold1 + fold2) == pytest.approx([2 / 3, 0])
    assert macro_f1(fold1 + fold2) == pytest.approx(1 / 3)  # (1.0 + 0.0) / 2 if averaged per fold


def test_comparison_refuses_different_protocols():
    with pytest.raises(SystemExit, match="protocol"):
        check_comparable([_run(), _run("b", lr=0.01)])


def test_comparison_refuses_different_test_windows():
    other = _run("b")
    other.cms["0"][0, 0] += 1
    with pytest.raises(SystemExit, match="windows"):
        check_comparable([_run(), other])
    check_comparable([_run(), _run("b", shift=3), _run("b", seed=1)])


def test_holm_is_monotone_and_capped():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]
    assert two_sided_p(np.ones(99)) == pytest.approx(2 / 100)
    assert two_sided_p(np.zeros(9)) == 1.0


def test_report_covers_every_model_and_seed():
    runs = {m: [_run(m, s, shift=i) for s in range(3)] for i, m in enumerate(("a", "b", "c"))}
    for model_runs in runs.values():
        for run in model_runs:
            run.config.update(dataset="d", window_time=3.0)
    text = report(runs, "a", n_boot=20)
    assert "difference from a" in text and "fewer than 3 seeds" not in text
    assert text.count("  b") >= 2 and text.count("  c") >= 2
