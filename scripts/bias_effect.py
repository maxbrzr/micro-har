"""Per-class dropout bias of the max-pooled features, and test F1 when that bias is added back at eval time."""
import sys, numpy as np, torch
from pathlib import Path
sys.argv += []
exec(open(sys.argv[0].replace("bias_effect.py", "pooling_probe.py")).read().split("K = data.n_classes")[0])
K = data.n_classes
STATIC = {"Sitting", "Standing", "Laying"}
per_class = {k: [] for k in range(K)}
preds = {"as trained": [], "bias added": []}; ys = []
for fi in folds:
    loaders, _ = data.fold(data.splits[fi], 64)
    _, x0 = next(iter(loaders["train"]))
    model = NanoHAR(x0.shape[2], K, x0.shape[1]); model.load_state_dict(torch.load(run / f"model_split_{fi}.pt")); model.eval()
    s, l, y = sequences(model, loaders["train"])
    off = pool(s, l, "max/max")
    on = torch.stack([pool(*sequences(model, loaders["train"], mc=True)[:2], "max/max") for _ in range(3)]).mean(0)
    sd = off.std(0)
    for k in range(K):
        m = y == k
        if m.any(): per_class[k].append((((on[m] - off[m]).mean(0)) / sd).mean().item())
    shift = (on - off).mean(0)                      # what the classifier saw on average during training
    st, lt, yt = sequences(model, loaders["test"])
    with torch.no_grad():
        pt = pool(st, lt, "max/max")
        preds["as trained"].append(model.classifier(pt).argmax(1))
        preds["bias added"].append(model.classifier(pt + shift).argmax(1))
    ys.append(yt)
yy = torch.cat(ys)
print("signed shift of max-pooled features (dropout on - off), std units, per class:")
for k in range(K):
    if per_class[k]: print(f"  {acts[k][:20]:20s} {'static' if acts[k] in STATIC else '':7s} {np.mean(per_class[k]):+.3f}")
for h, p in preds.items():
    f = f1s(torch.cat(p), yy, K) * 100
    print(f"test F1 {h:11s}: macro {np.nanmean(f):.1f}  | " + " ".join(f"{acts[k][:8]} {f[k]:.1f}" for k in range(K) if not np.isnan(f[k])))
