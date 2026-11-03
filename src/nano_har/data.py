"""whar-datasets pipeline: download, window, subject-independent folds, per-fold normalization."""
from __future__ import annotations

from pathlib import Path

from whar_datasets import (
    LKSOSplitter,
    Loader,
    PostProcessingPipeline,
    PreProcessingPipeline,
    TorchAdapter,
    WHARDatasetID,
    get_dataset_cfg,
)
from whar_datasets.utils.types import NormType


class WharData:
    """Leave-k-subjects-out folds of one dataset. Normalization statistics come from each fold's training set."""

    def __init__(self, dataset: str, datasets_dir: str | Path, window_time: float, seed: int, num_folds: int):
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

    def fold(self, split, batch_size: int) -> tuple[dict, dict[int, float]]:
        """Train/val/test DataLoaders yielding (labels, inputs), plus training-set class weights."""
        post = PostProcessingPipeline(self.cfg, self._pre, self._window_df, split.train_indices)
        samples = post.run()
        loader = Loader(self._activity_df, self._session_df, self._window_df, post.samples_dir, samples)
        adapter = TorchAdapter(self.cfg, loader, split)
        return adapter.get_dataloaders(batch_size=batch_size), loader.get_class_weights(split.train_indices)
