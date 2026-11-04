"""Training protocol of har-benchmarking / HARena.

AdamW + cosine annealing, class-weighted cross-entropy, early stopping on validation macro-F1 with the
best weights restored, one model per subject-independent fold. Each finished fold is written to
`result.json`, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .model import count_parameters
from .registry import build_model


@dataclass(frozen=True)
class TrainConfig:
    model: str = "nano-har"
    dataset: str = "hapt"
    window_time: float = 3.0
    seed: int = 0
    num_folds: int = 10
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    class_weights: bool = True
    val_subjects: int = (
        0  # >0: validate on whole held-out training subjects, not on their windows
    )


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
    model, loaders, cfg: TrainConfig, n_classes, weights, device
) -> tuple[int, int]:
    """Train with early stopping, leave the best weights in `model`; returns (best_epoch, epochs_run)."""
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1)
    )

    best_f1, best_epoch, best_state, stale, epochs_run = float("-inf"), -1, None, 0, 0
    pbar = tqdm(total=len(loaders["train"]) * cfg.epochs, desc="Training", unit="step")
    for epoch in range(cfg.epochs):
        model.train()
        total, count = 0.0, 0
        for labels, inputs in loaders["train"]:
            labels, inputs = labels.to(device), inputs.to(device)
            loss = criterion(model(inputs), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
            pbar.update(1)
        scheduler.step()
        epochs_run = epoch + 1

        val = evaluate(model, loaders["val"], n_classes, device)
        pbar.set_postfix(
            {
                "epoch": str(epochs_run),
                "loss": f"{total / max(count, 1):.4f}",
                "val_f1": f"{val['f1']:.4f}",
            }
        )
        if val["f1"] > best_f1:
            best_f1, best_epoch, stale = val["f1"], epoch, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= cfg.patience:
                tqdm.write(f"  early stop, best epoch {best_epoch + 1}")
                break
    pbar.close()
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch, epochs_run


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
    payload = {
        "config": asdict(cfg),
        "n_splits": n_splits,
        "completed": len(done),
        "test_f1_mean": statistics.fmean(f1s) if f1s else None,
        "test_f1_std": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
        "splits": [done[i] for i in sorted(done)],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)  # never leave a half-written result behind


def run_name(
    model: str, dataset: str, seed: int, window_time: float, val_subjects: int = 0
) -> str:
    suffix = f"_valsubj{val_subjects}" if val_subjects else ""
    return f"{model}_{dataset}_seed{seed}_window{window_time:g}s{suffix}"


def run_experiment(
    cfg: TrainConfig,
    data,
    output_dir: Path,
    device: torch.device,
    splits: str | None = None,
    override: bool = False,
) -> Path:
    """Train cfg.model on the selected folds of `data`; returns the run folder."""
    run_dir = Path(output_dir) / run_name(
        cfg.model, cfg.dataset, cfg.seed, cfg.window_time, cfg.val_subjects
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    done = _load_previous(result_path, cfg, override)

    for index in parse_splits(splits, len(data.splits)):
        if index in done:
            print(f"fold {index}: already complete, skipping", flush=True)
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
        print(
            f"fold {index}: {cfg.model}, T={T}, D={D}, C={data.n_classes}, {params} params, {device}",
            flush=True,
        )
        best_epoch, epochs_run = train_fold(
            model, loaders, cfg, data.n_classes, weights, device
        )

        val = evaluate(model, loaders["val"], data.n_classes, device)
        test = evaluate(model, loaders["test"], data.n_classes, device)
        print(
            f"fold {index}: test F1 {test['f1']:.4f}  accuracy {test['accuracy']:.4f}",
            flush=True,
        )
        torch.save(
            {k: v.cpu() for k, v in model.state_dict().items()},
            run_dir / f"model_split_{index}.pt",
        )
        done[index] = {
            "split": index,
            "params": params,
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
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
    return run_dir
