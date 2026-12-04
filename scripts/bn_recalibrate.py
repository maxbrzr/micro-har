"""Frozen MicroHAR checkpoints: recompute BatchNorm statistics with dropout off, then re-evaluate (no training).

Dropout sits right before fusion, so the fusion BatchNorms (fusion.bn, long_bn) learn their running variance from
dropped-out features, which test-time inputs never have. Variants:
  base    the saved checkpoint as trained
  fusion  only the BatchNorms after dropout recomputed, on the training windows with dropout off
  all     every BatchNorm recomputed the same way ("precise BN")
Usage: uv run python scripts/bn_recalibrate.py DATASET SEED [--datasets-dir DIR] [--model micro-har]
"""
import argparse, copy, json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from micro_har.data import WharData
from micro_har.evaluate import paired_bootstrap, two_sided_p
from micro_har.metrics import macro_f1
from micro_har.registry import build_model

K = 0  # number of classes, set in main()


@torch.no_grad()
def recalibrate(model: nn.Module, loader, which: str) -> nn.Module:
    m = copy.deepcopy(model)
    after_dropout = {id(m.fusion.bn), id(m.long_bn)}
    bns = [b for b in m.modules() if isinstance(b, nn.BatchNorm2d | nn.BatchNorm1d)
           and (which == "all" or id(b) in after_dropout)]
    m.eval()
    for b in bns:
        b.reset_running_stats(); b.momentum = None; b.train()  # cumulative average over all training batches
    for _, x in loader:
        m(x.float())
    return m.eval()


@torch.no_grad()
def by_subject(model, loader, subjects):
    cms, seen = {}, 0
    for y, x in loader:
        p = model(x.float()).argmax(1).numpy()
        for s, t, q in zip(subjects[seen:seen + len(y)], y.numpy(), p):
            cms.setdefault(str(s), np.zeros((K, K), int))[t, q] += 1
        seen += len(y)
    return cms


def main() -> None:
    global K
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("seed", type=int)
    ap.add_argument("--datasets-dir", default="datasets"); ap.add_argument("--model", default="micro-har")
    args = ap.parse_args()
    torch.set_num_threads(4)

    run = Path("runs") / f"{args.model}_{args.dataset}_seed{args.seed}_window3s"
    cfg = json.loads((run / "result.json").read_text())["config"]
    data = WharData(args.dataset, args.datasets_dir, 3.0, args.seed, cfg["num_folds"], cfg["val_fraction"])
    K = data.n_classes
    variants = ["base", "fusion", "all"]
    cms = {v: {} for v in variants}
    for i, split in enumerate(data.splits):
        if not (run / f"model_split_{i}.pt").exists():
            continue
        loaders, _ = data.fold(split, 256)
        _, x0 = next(iter(loaders["train"]))
        model = build_model(args.model, x0.shape[1], x0.shape[2], K)
        model.load_state_dict(torch.load(run / f"model_split_{i}.pt")); model.eval()
        subj = np.asarray(data.test_subjects(split))
        for v in variants:
            m = model if v == "base" else recalibrate(model, loaders["train"], v)
            for s, cm in by_subject(m, loaders["test"], subj).items():
                cms[v][f"{i}/{s}"] = cms[v].get(f"{i}/{s}", 0) + cm
        print(f"fold {i}: " + "  ".join(f"{v} {100 * macro_f1(sum(cms[v][k] for k in cms[v] if k.startswith(f'{i}/'))):.1f}"
                                         for v in variants), flush=True)

    saved = json.loads((run / "result.json").read_text())["test_f1_pooled"] * 100
    print(f"\n{args.dataset} seed {args.seed}: saved pooled F1 {saved:.1f}")
    for v in variants:
        f = 100 * macro_f1(sum(cms[v].values()))
        line = f"  {v:6s} {f:.1f}"
        if v != "base":
            boots = 100 * paired_bootstrap([cms["base"]], [cms[v]], n_boot=2000)
            d = f - 100 * macro_f1(sum(cms["base"].values()))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            line += f"   vs base {d:+.1f} [{lo:+.1f}, {hi:+.1f}], p {two_sided_p(boots):.3f}"
        print(line)


if __name__ == "__main__":
    main()
