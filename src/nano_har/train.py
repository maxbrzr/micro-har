"""Training protocol: one model per subject-independent fold, identical for every architecture.

AdamW with class-weighted cross-entropy. Validation uses the held-out sessions of the training subjects: the
learning rate halves and training stops based on validation loss, and the weights with the lowest validation
loss are restored. Each finished fold is written to `result.json`, so an interrupted run resumes.
"""

from __future__ import annotations

import json
import random
import statistics
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .metrics import macro_f1, per_class_f1
from .model import count_parameters
from .baselines.random_forest import RandomForestHAR
from .registry import build_model


@dataclass(frozen=True)
class TrainConfig:
    model: str = "nano-har"
    dataset: str = "hapt"
    window_time: float = 3.0
    seed: int = 0
    num_folds: int = 10
    epochs: int = 150          # upper limit; validation loss normally stops the run earlier
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15         # epochs without improvement before stopping
    lr_patience: int = 5       # the learning rate is multiplied by lr_factor every this many such epochs
    lr_factor: float = 0.5
    min_delta: float = 1e-3    # relative drop in validation loss that counts as an improvement
    val_fraction: float = 0.15 # share of each activity's non-test windows used for validation
    class_weights: bool = True


class RunLog:
    """Appends timestamped lines to a file, so resumed runs extend the same log."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def __call__(self, message: str, echo: bool = True) -> None:
        if echo:
            tqdm.write(message)
        with self.path.open("a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_splits(spec: str | None, n: int) -> list[int]:
    """Expand "0,2,5-7" into fold indices; None selects all."""
    if not spec:
        return list(range(n))
    selected: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        start, _, end = part.partition("-")
        selected.update(range(int(start), int(end or start) + 1))
    if bad := sorted(i for i in selected if not 0 <= i < n):
        raise ValueError(f"splits {bad} out of range; there are {n} folds (0-{n - 1})")
    return sorted(selected)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, n_classes: int, device: torch.device, criterion=None
) -> dict:
    """Accuracy, macro-F1 and per-class F1. Macro-F1 leaves out classes absent from `loader`, as in HARena."""
    model.eval()
    confusion = torch.zeros(n_classes, n_classes, dtype=torch.long)
    total_loss = 0.0
    for labels, inputs in loader:
        logits = model(inputs.to(device))
        if criterion is not None:
            total_loss += criterion(logits, labels.to(device)).item() * len(labels)
        pairs = labels.cpu() * n_classes + logits.argmax(dim=1).cpu()
        confusion += torch.bincount(pairs, minlength=n_classes**2).reshape(
            n_classes, n_classes
        )
    tp = confusion.diag().float()
    denom = confusion.sum(0).float() + confusion.sum(1).float()
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))
    support = confusion.sum(1)
    present = support > 0
    n = int(confusion.sum())
    return {
        "accuracy": tp.sum().item() / max(n, 1),
        "f1": f1[present].mean().item() if present.any() else 0.0,
        "per_class_f1": f1.tolist(),
        "support": support.tolist(),
        "loss": total_loss / max(n, 1) if criterion is not None else None,
    }


@torch.no_grad()
def confusion_by_subject(
    model: nn.Module, loader, subjects, n_classes: int, device: torch.device
) -> dict[str, list]:
    """Per-subject confusion matrices, cm[true, pred]. `subjects` aligns with the unshuffled `loader`."""
    model.eval()
    subjects = np.asarray(subjects)
    cms = {
        str(s): np.zeros((n_classes, n_classes), dtype=np.int64)
        for s in np.unique(subjects)
    }
    seen = 0
    for labels, inputs in loader:
        preds = model(inputs.to(device)).argmax(dim=1).cpu().numpy()
        for s, t, p in zip(subjects[seen : seen + len(labels)], labels.numpy(), preds):
            cms[str(s)][t, p] += 1
        seen += len(labels)
    if seen != len(subjects):
        raise ValueError(
            f"loader yielded {seen} windows for {len(subjects)} subject ids"
        )
    return {s: cm.tolist() for s, cm in cms.items()}


def train_fold(
    model, loaders, cfg: TrainConfig, n_classes, weights, device, log=None
) -> tuple[int, int, list[dict]]:
    """Train until validation loss stops improving and leave the best weights in `model`.

    Returns (best_epoch, epochs_run, history), with one history entry per epoch. Incomplete training batches
    are skipped: a batch of a few windows would take a full optimizer step and skew BatchNorm's statistics.
    Shuffling means different windows are left out each epoch.
    """
    model.to(device)
    weight = None
    if cfg.class_weights:
        weight = torch.tensor(
            [max(weights.get(c, 0.0), 0.0) for c in range(n_classes)],
            dtype=torch.float32,
        )
    criterion = nn.CrossEntropyLoss(weight=weight).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    best_loss, best_epoch, best_state, stale, epochs_run = float("inf"), -1, None, 0, 0
    history: list[dict] = []
    pbar = tqdm(total=len(loaders["train"]) * cfg.epochs, desc="Training", unit="step")
    for epoch in range(cfg.epochs):
        model.train()
        total, count = 0.0, 0
        lr = optimizer.param_groups[0]["lr"]
        for labels, inputs in loaders["train"]:
            pbar.update(1)
            if len(labels) < cfg.batch_size:
                continue
            labels, inputs = labels.to(device), inputs.to(device)
            loss = criterion(model(inputs), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
        epochs_run = epoch + 1

        val = evaluate(model, loaders["val"], n_classes, device, criterion)
        history.append(
            {
                "epoch": epochs_run,
                "lr": lr,
                "train_loss": total / max(count, 1),
                "val_loss": val["loss"],
                "val_f1": val["f1"],
                "val_accuracy": val["accuracy"],
            }
        )
        pbar.set_postfix(
            {
                "epoch": str(epochs_run),
                "loss": f"{total / max(count, 1):.4f}",
                "val_loss": f"{val['loss']:.4f}",
            }
        )
        improved = val["loss"] < best_loss * (1 - cfg.min_delta)
        if log is not None:
            log(
                f"epoch {epochs_run} lr {lr:.2e} train_loss {history[-1]['train_loss']:.4f} "
                f"val_loss {val['loss']:.4f} val_f1 {val['f1']:.4f} val_acc {val['accuracy']:.4f}"
                f"{' best' if improved else ''}",
                echo=False,
            )
        if improved:
            best_loss, best_epoch, stale = val["loss"], epoch, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= cfg.patience:
                message = f"early stop, best epoch {best_epoch + 1}"
                log(message) if log is not None else tqdm.write(f"  {message}")
                break
            if stale % cfg.lr_patience == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= cfg.lr_factor
    pbar.close()
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch, epochs_run, history


def fit_forest(model: RandomForestHAR, loaders, seed: int) -> tuple[int, int, list[dict]]:
    """Fit the random forest on every training window of the fold (validation windows stay unused, as there is no
    early stopping). The seed of the run seeds the forest. Returns the same triple as train_fold."""
    xs, ys = [], []
    for labels, inputs in loaders["train"]:
        xs.append(inputs.numpy())
        ys.append(labels.numpy())
    model.forest.set_params(random_state=seed)
    model.fit(np.concatenate(xs), np.concatenate(ys))
    return 0, 1, [{"epoch": 1, "n_nodes": model.n_nodes}]


def _load_previous(path: Path, cfg: TrainConfig, override: bool) -> dict[int, dict]:
    if override or not path.exists():
        return {}
    saved = json.loads(path.read_text())
    # Fields added since a run was written take their defaults.
    if {**asdict(TrainConfig()), **saved["config"]} != asdict(cfg):
        raise SystemExit(
            f"{path} was written with a different config; pass --override to start fresh"
        )
    return {r["split"]: r for r in saved["splits"]}


def _write_result(
    path: Path, cfg: TrainConfig, done: dict[int, dict], n_splits: int
) -> None:
    f1s = [r["test"]["f1"] for r in done.values()]
    # Primary score: one confusion matrix over every finished fold, then per-class F1, then the average.
    pooled_cm = None
    if done and all("test_confusion_by_subject" in r for r in done.values()):
        pooled_cm = sum(
            np.asarray(cm) for r in done.values() for cm in r["test_confusion_by_subject"].values()
        )
    payload = {
        "config": asdict(cfg),
        "n_splits": n_splits,
        "completed": len(done),
        "test_f1_pooled": macro_f1(pooled_cm) if pooled_cm is not None else None,
        "test_per_class_f1_pooled": per_class_f1(pooled_cm).tolist() if pooled_cm is not None else None,
        "test_f1_mean": statistics.fmean(f1s) if f1s else None,
        "test_f1_std": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
        "splits": [done[i] for i in sorted(done)],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)  # never leave a half-written result behind


def run_name(model: str, dataset: str, seed: int, window_time: float) -> str:
    return f"{model}_{dataset}_seed{seed}_window{window_time:g}s"


def run_experiment(
    cfg: TrainConfig,
    data,
    output_dir: Path,
    device: torch.device,
    splits: str | None = None,
    override: bool = False,
) -> Path:
    """Train cfg.model on the selected folds of `data`; returns the run folder."""
    run_dir = Path(output_dir) / run_name(cfg.model, cfg.dataset, cfg.seed, cfg.window_time)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "train.log")
    log(f"start device={device} splits={splits or 'all'} override={override} config={json.dumps(asdict(cfg))}", echo=False)
    try:
        _run_folds(cfg, data, run_dir, device, splits, override, log)
    except BaseException:
        log(traceback.format_exc().rstrip(), echo=False)
        raise
    log("run finished", echo=False)
    return run_dir


def _run_folds(cfg: TrainConfig, data, run_dir: Path, device, splits, override, log: RunLog) -> None:
    result_path = run_dir / "result.json"
    done = _load_previous(result_path, cfg, override)
    if done:  # same name and settings can still mean a different architecture for this input shape
        loaders, _ = data.fold(data.splits[min(done)], cfg.batch_size)
        _, sample = next(iter(loaders["train"]))
        current = count_parameters(build_model(cfg.model, sample.shape[1], sample.shape[2], data.n_classes))
        if current != done[min(done)]["params"]:
            raise SystemExit(
                f"{run_dir} holds a {done[min(done)]['params']}-parameter model, but {cfg.model} now has "
                f"{current} parameters here; move that folder away or pass --override"
            )

    for index in parse_splits(splits, len(data.splits)):
        if index in done:
            log(f"fold {index}: already complete, skipping")
            continue
        split = data.splits[index]
        loaders, weights = data.fold(split, cfg.batch_size)
        _, sample = next(iter(loaders["train"]))
        if sample.ndim != 3:
            raise ValueError(f"expected inputs (B, T, D), got {tuple(sample.shape)}")
        T, D = sample.shape[1], sample.shape[2]

        seed_everything(cfg.seed)  # same init whichever folds are selected
        model = build_model(cfg.model, T, D, data.n_classes)
        params = count_parameters(model)
        log(f"fold {index}: {cfg.model}, T={T}, D={D}, C={data.n_classes}, {params} params, {device}")
        if isinstance(model, RandomForestHAR):
            best_epoch, epochs_run, history = fit_forest(model, loaders, cfg.seed)
            log(f"fold {index}: forest with {model.n_nodes} nodes")
        else:
            best_epoch, epochs_run, history = train_fold(
                model, loaders, cfg, data.n_classes, weights, device,
                lambda message, echo=True, i=index: log(f"fold {i}: {message}", echo=echo),
            )

        val = evaluate(model, loaders["val"], data.n_classes, device)
        test = evaluate(model, loaders["test"], data.n_classes, device)
        log(f"fold {index}: test F1 {test['f1']:.4f}  accuracy {test['accuracy']:.4f}")
        torch.save(
            {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.state_dict().items()},  # forest: trees
            run_dir / f"model_split_{index}.pt",
        )
        done[index] = {
            "split": index,
            "params": params,
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "history": history,
            "val": val,
            "test": test,
            "test_confusion_by_subject": confusion_by_subject(
                model,
                loaders["test"],
                data.test_subjects(split),
                data.n_classes,
                device,
            ),
            "sizes": {k: len(v.dataset) for k, v in loaders.items()},
        }
        # Written after the checkpoint, so a fold never counts as complete without its weights.
        _write_result(result_path, cfg, done, len(data.splits))
    if done:
        result = json.loads(result_path.read_text())
        log(f"{result['completed']}/{result['n_splits']} folds, pooled test macro-F1 {result['test_f1_pooled']}, "
            f"per-fold mean {result['test_f1_mean']:.4f}", echo=False)
