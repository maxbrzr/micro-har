"""whar-datasets pipeline: download, window, subject-independent folds, per-fold normalization."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from whar_datasets import (
    LKSOSplitter,
    Loader,
    PostProcessingPipeline,
    PreProcessingPipeline,
    Split,
    TorchAdapter,
    WHARDatasetID,
    get_dataset_cfg,
)
from whar_datasets.utils.types import NormType


def _window_subjects(indices, window_df: pd.DataFrame, session_df: pd.DataFrame) -> np.ndarray:
    sessions = window_df.loc[list(indices), "session_id"].to_numpy()
    return session_df.drop_duplicates("session_id").set_index("session_id")["subject_id"].loc[sessions].to_numpy()


def subject_val_split(split, window_df, session_df, n: int, seed: int) -> Split:
    """Move validation onto `n` whole training subjects; the test subjects stay as they are.

    All non-test windows are reused, because no train/val overlap can occur across subjects. Subjects
    covering the most activities are chosen (ties broken by `seed`), so validation macro-F1 sees as many
    classes as possible.
    """
    test = set(split.test_indices)
    pool = [i for i in window_df.index.tolist() if i not in test]
    subjects = _window_subjects(pool, window_df, session_df)
    ids = np.random.default_rng(seed).permutation(np.unique(subjects))
    if n >= len(ids):
        raise ValueError(f"cannot hold out {n} of {len(ids)} training subjects")
    meta = session_df.drop_duplicates("session_id")
    n_activities = meta.groupby("subject_id")["activity_id"].nunique()
    chosen = set(sorted(ids.tolist(), key=lambda s: -n_activities[s])[:n])
    return Split(
        identifier=f"{split.identifier}_valsubj{n}",
        train_indices=[i for i, s in zip(pool, subjects) if s not in chosen],
        val_indices=[i for i, s in zip(pool, subjects) if s in chosen],
        test_indices=list(split.test_indices),
    )


class WharData:
    """Leave-k-subjects-out folds of one dataset. Normalization statistics come from each fold's training set."""

    def __init__(self, dataset: str, datasets_dir: str | Path, window_time: float, seed: int, num_folds: int,
                 val_subjects: int = 0):
        cfg = get_dataset_cfg(WHARDatasetID(dataset))
        # Samples are cached by split hash, not window length, so each window gets its own root.
        cfg.datasets_dir = str(Path(datasets_dir) / dataset / f"window_{window_time:g}")
        cfg.window_time = window_time
        cfg.normalization = NormType.STD_GLOBALLY
        cfg.seed = seed
        cfg.num_folds = num_folds
        cfg.cache_each_split = True
        cfg.in_memory = True
        cfg.execution_backend = "process"
        self.cfg = cfg
        self.n_classes = cfg.num_of_activities
        self._pre = PreProcessingPipeline(cfg)
        self._activity_df, self._session_df, self._window_df = self._pre.run()
        self.splits = LKSOSplitter(cfg).get_splits(self._session_df, self._window_df)
        if val_subjects:
            self.splits = [
                subject_val_split(s, self._window_df, self._session_df, val_subjects, seed + i)
                for i, s in enumerate(self.splits)
            ]

    def test_subjects(self, split) -> np.ndarray:
        """Subject id of each test window, in the order of the unshuffled test loader."""
        return _window_subjects(split.test_indices, self._window_df, self._session_df)

    def fold(self, split, batch_size: int) -> tuple[dict, dict[int, float]]:
        """Train/val/test DataLoaders yielding (labels, inputs), plus training-set class weights."""
        post = PostProcessingPipeline(self.cfg, self._pre, self._window_df, split.train_indices)
        samples = post.run()
        loader = Loader(self._activity_df, self._session_df, self._window_df, post.samples_dir, samples)
        adapter = TorchAdapter(self.cfg, loader, split)
        return adapter.get_dataloaders(batch_size=batch_size), loader.get_class_weights(split.train_indices)
