"""whar-datasets pipeline: download, window, subject-independent folds, per-fold normalization."""
from __future__ import annotations

import os as _os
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
from whar_datasets.processing.steps import extracting_step as _extracting_step
from whar_datasets.processing.utils import extracting as _extracting
from whar_datasets.utils.types import NormType

# On ExFAT disks macOS writes "._name" sidecar files for extended attributes. whar-datasets treats "._x.rar" as a
# second archive (the suffix matches) and unrar fails on it, so leave those files out of the archive search.
_find_archives = _extracting_step.find_archives
_extracting_step.find_archives = lambda root: [p for p in _find_archives(root) if not p.name.startswith("._")]


class _OsWithoutSidecars:
    """`os` for whar-datasets' extraction module, whose only use of it is the os.walk that looks for nested archives.
    That walk lists "._x.zip" sidecars, and extracting x.zip deletes it and macOS its sidecar with it, so the walk
    then opens a file that is gone (MotionSense on the SSD). Skip sidecars and __MACOSX folders in that walk."""

    def __getattr__(self, name):
        return getattr(_os, name)

    @staticmethod
    def walk(top, *args, **kwargs):
        for root, dirs, files in _os.walk(top, *args, **kwargs):
            dirs[:] = [d for d in dirs if d != "__MACOSX" and not d.startswith("._")]
            yield root, dirs, [f for f in files if not f.startswith("._")]


_extracting.os = _OsWithoutSidecars()


def _window_subjects(indices, window_df: pd.DataFrame, session_df: pd.DataFrame) -> np.ndarray:
    sessions = window_df.loc[list(indices), "session_id"].to_numpy()
    return session_df.drop_duplicates("session_id").set_index("session_id")["subject_id"].loc[sessions].to_numpy()


def session_val_split(split, window_df: pd.DataFrame, session_df: pd.DataFrame, fraction: float, seed: int) -> Split:
    """Hold out `fraction` of each activity's non-test windows for validation.

    For each activity, randomly ordered sessions go to validation whole until the target is reached. The last
    session is cut so the target is exact: its first windows go to validation, and training windows that
    overlap them are dropped. Windows of different sessions never overlap, so nothing else is discarded.
    """
    pool = window_df.loc[sorted({*split.train_indices, *split.val_indices})]
    activities = session_df.drop_duplicates("session_id").set_index("session_id")["activity_id"]
    rng = np.random.default_rng(seed)
    val: set[int] = set()
    dropped: set[int] = set()
    for _, windows in pool.groupby(pool["session_id"].map(activities)):
        remaining = max(1, round(fraction * len(windows))) if len(windows) > 1 else 0
        for session in rng.permutation(windows["session_id"].unique()):
            if remaining == 0:
                break
            group = windows[windows["session_id"] == session].sort_values("start_index")
            held = group.iloc[:remaining]
            rest = group.iloc[remaining:]
            val.update(held.index.tolist())
            dropped.update(rest.index[rest["start_index"] < held["end_index"].max()].tolist())
            remaining -= len(held)
    return Split(
        identifier=f"{split.identifier}_sessionval{fraction:g}",
        train_indices=[i for i in pool.index.tolist() if i not in val and i not in dropped],
        val_indices=sorted(val),
        test_indices=list(split.test_indices),
    )


def whar_config(dataset: str, datasets_dir: str | Path, window_time: float, seed: int = 0, num_folds: int = 10):
    """whar-datasets configuration of one dataset as used here (window, normalization, caching)."""
    cfg = get_dataset_cfg(WHARDatasetID(dataset))
    # Samples are cached by split hash, not window length, so each window gets its own root.
    cfg.datasets_dir = str(Path(datasets_dir) / dataset / f"window_{window_time:g}")
    cfg.window_time = window_time
    cfg.normalization = NormType.STD_GLOBALLY
    cfg.seed = seed
    cfg.num_folds = num_folds
    cfg.val_percentage = 0.0  # validation comes from session_val_split
    cfg.cache_each_split = True
    cfg.in_memory = True
    cfg.execution_backend = "process"
    return cfg


def download(dataset: str, datasets_dir: str | Path, window_time: float) -> None:
    """Only download a dataset (no extraction, parsing or windowing), e.g. on a cluster's login node: the rest of the
    preprocessing then runs where WharData is first created, without internet access."""
    PreProcessingPipeline(whar_config(dataset, datasets_dir, window_time)).downloading_step.run(False)


class WharData:
    """Leave-k-subjects-out folds of one dataset. Normalization statistics come from each fold's training set."""

    def __init__(self, dataset: str, datasets_dir: str | Path, window_time: float, seed: int, num_folds: int,
                 val_fraction: float = 0.15, subject_map: dict | None = None):
        """subject_map: renames subject ids before the folds are drawn, to reproduce the folds of a run trained on
        another download of the dataset, whose ids whar-datasets assigned in another file-listing order
        (findings 11.15; see subject_counts)."""
        cfg = whar_config(dataset, datasets_dir, window_time, seed, num_folds)
        self.cfg = cfg
        self.n_classes = cfg.num_of_activities
        self._pre = PreProcessingPipeline(cfg)
        self._activity_df, self._session_df, self._window_df = self._pre.run()
        if subject_map:
            ids = self._session_df["subject_id"]
            self._session_df["subject_id"] = ids.map(lambda i: type(i)(subject_map.get(str(i), i)))
        self.splits = LKSOSplitter(cfg).get_splits(self._session_df, self._window_df)
        self.splits = [
            session_val_split(s, self._window_df, self._session_df, val_fraction, seed + i)
            for i, s in enumerate(self.splits)
        ]

    def subject_counts(self) -> dict[str, int]:
        """Windows per subject id, which identify the subjects of a dataset across downloads."""
        ids, counts = np.unique(_window_subjects(self._window_df.index, self._window_df, self._session_df),
                                return_counts=True)
        return {str(i): int(c) for i, c in zip(ids, counts)}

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
