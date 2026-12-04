"""Frozen NanoHAR checkpoints on HAPT: dropout bias of max vs mean, and linear probes on max vs mean pooled features."""
# Usage: uv run python scripts/pooling_probe.py hapt 0 0,1,2   (dataset must be on disk, run with checkpoints)
import sys, json, numpy as np, torch
from pathlib import Path
from micro_har.data import WharData
from micro_har.model import NanoHAR
torch.manual_seed(0)
ds, seed, folds = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
run = Path("runs") / f"nano-har_{ds}_seed{seed}_window3s"
data = WharData(ds, "datasets", 3.0, seed, min(10, 30), 0.15)
from whar_datasets.config.getter import get_dataset_cfg, WHARDatasetID
acts = get_dataset_cfg(WHARDatasetID(ds)).selected_activities

def sequences(model, loader, mc=False):
    """Fused time series of both views, (N, F, T') each, plus labels. mc=True keeps dropout on."""
    model.eval(); model.dropout.train(mc)
    S, L, Y = [], [], []
    with torch.no_grad():
        for y, x in loader:
            h = x.float().unsqueeze(1)
            for i, block in enumerate(model.encoder):
                h = block(h)
                if i == model.n_short - 1: short = h
            S.append(model.fusion(model.dropout(short)).squeeze(-1))
            L.append(model.long_bn(model.fusion.project(model.dropout(h))).squeeze(-1))
            Y.append(y)
    return torch.cat(S), torch.cat(L), torch.cat(Y).long()

def pool(s, l, how):
    f = {"max": lambda v: v.amax(2), "mean": lambda v: v.mean(2)}
    a, b = how.split("/")
    return torch.cat([f[a](s), f[b](l)], 1)

def probe(xtr, ytr, xte, yte, K, w):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    lin = torch.nn.Linear(xtr.shape[1], K); opt = torch.optim.LBFGS(lin.parameters(), max_iter=300)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    def closure():
        opt.zero_grad(); loss = lossf(lin(xtr), ytr) + 1e-3 * lin.weight.pow(2).sum(); loss.backward(); return loss
    opt.step(closure)
    return lin(xte).argmax(1)

def f1s(pred, y, K):
    out = []
    for k in range(K):
        tp = ((pred == k) & (y == k)).sum().item(); fp = ((pred == k) & (y != k)).sum().item(); fn = ((pred != k) & (y == k)).sum().item()
        out.append(2 * tp / (2 * tp + fp + fn) if (y == k).any() else np.nan)
    return np.array(out)

K = data.n_classes
agg = {h: [] for h in ["max/max", "max/mean", "mean/mean"]}
bias_rows = []
for fi in folds:
    loaders, weights = data.fold(data.splits[fi], 64)
    _, x0 = next(iter(loaders["train"]))
    model = NanoHAR(x0.shape[2], K, x0.shape[1])
    model.load_state_dict(torch.load(run / f"model_split_{fi}.pt")); model.eval()
    s, l, y = sequences(model, loaders["train"])
    # 1) dropout bias: same windows, dropout on vs off, averaged over 5 dropout draws
    sm, lm = zip(*[sequences(model, loaders["train"], mc=True)[:2] for _ in range(5)])
    sm, lm = torch.stack(sm).mean(0), torch.stack(lm).mean(0)
    for how in ("max", "mean"):
        p = (lambda v: v.amax(2)) if how == "max" else (lambda v: v.mean(2))
        off = torch.cat([p(s), p(l)], 1); on = torch.cat([sm.amax(2) if how == "max" else sm.mean(2), lm.amax(2) if how == "max" else lm.mean(2)], 1)
        # per-draw pooling (pool each draw then average) is what training sees
        on = torch.stack([torch.cat([p(a), p(b)], 1) for a, b in [sequences(model, loaders["train"], mc=True)[:2] for _ in range(3)]]).mean(0)
        shift = ((on - off).mean(0) / off.std(0)).abs().mean().item()
        # static vs other windows
        bias_rows.append((fi, how, shift))
    # 2) probes on frozen features
    st, lt, yt = sequences(model, loaders["test"])
    w = torch.tensor([weights.get(k, 0.0) for k in range(K)], dtype=torch.float32) if isinstance(weights, dict) else None
    for how in agg:
        pred = probe(pool(s, l, how), y, pool(st, lt, how), yt, K, w)
        agg[how].append((pred, yt))
    print(f"fold {fi} done", flush=True)

print("\n1) Dropout bias on training windows: |mean shift| of pooled features, in feature std units")
for how in ("max", "mean"):
    print(f"   {how:4s}: {np.mean([r[2] for r in bias_rows if r[1] == how]):.3f}")
print("\n2) Linear probe on frozen features (pooled over folds), per-class F1:")
res = {}
for how, pairs in agg.items():
    pred = torch.cat([p for p, _ in pairs]); yy = torch.cat([t for _, t in pairs]); res[how] = f1s(pred, yy, K) * 100
print(f"   {'class':22s} " + " ".join(f"{h:>10s}" for h in res))
for k in range(K):
    if np.isnan(res['max/max'][k]): continue
    print(f"   {acts[k][:22]:22s} " + " ".join(f"{res[h][k]:10.1f}" for h in res))
print(f"   {'macro':22s} " + " ".join(f"{np.nanmean(res[h]):10.1f}" for h in res))
