"""The folded memory layout of the paper (Sec. 4.7) for any model, applied as a module swap (no retraining).

A convolution that slides over time only (kernel width 1) and convolves each input map separately (groups equal to
its input maps, which includes a convolution from one map) acts on every sensor channel alone. On an unfolded
activation (B, c, t, D), the same computation is one depthwise convolution on the folded view (B, D * c, t, 1) with
the weights repeated for every sensor channel. In TFLite's NHWC, both views are the same memory, (t, D, c) and
(t, 1, D * c), so after fuse_reshapes.py the switch is a free reshape. The folding divides the output positions of
the convolution by D (rule R5) at the cost of repeating its weights in flash, exactly as for MicroHAR (deploy.py).

A BatchNorm that directly consumes such a convolution is folded into its weights first. Otherwise it would sit on
the unfolded side of the reshape, where the converter cannot fuse it, and run as extra elementwise operators, which
would penalize the folded model. fold_model() checks that the folded model computes the same outputs.
"""
from __future__ import annotations

import copy

import torch
import torch.fx
import torch.nn as nn


def foldable(conv: nn.Module) -> bool:
    return (isinstance(conv, nn.Conv2d) and conv.kernel_size[1] == 1 and conv.stride[1] == 1
            and conv.padding[1] == 0 and conv.dilation[1] == 1 and conv.groups == conv.in_channels
            and conv.padding_mode == "zeros")


class FoldedConv(nn.Module):
    """A per-channel temporal convolution run on the folded view of a (B, c, t, D) activation."""

    def __init__(self, conv: nn.Conv2d, D: int):
        super().__init__()
        self.D, self.c_in, self.c_out = D, conv.in_channels, conv.out_channels
        self.conv = nn.Conv2d(D * conv.in_channels, D * conv.out_channels, conv.kernel_size, conv.stride,
                              conv.padding, conv.dilation, groups=D * conv.in_channels, bias=True)
        with torch.no_grad():
            # Group d * c_in + j produces outputs (d * c_in + j) * m + q = d * c_out + (j * m + q): channel j * m + q
            # of sensor channel d, the unfolded order.
            self.conv.weight.copy_(conv.weight.repeat(D, 1, 1, 1))
            bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels)
            self.conv.bias.copy_(bias.repeat(D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, c, t, D = x.shape
        h = self.conv(x.permute(0, 3, 1, 2).reshape(B, D * c, t, 1))   # (B, D*c, t, 1): channel d * c + j
        return h.reshape(B, D, self.c_out, h.shape[2]).permute(0, 2, 3, 1)


class RawFoldedConv(FoldedConv):
    """FoldedConv inside a FoldedBlock: its input is already on the folded view."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FoldedBlock(nn.Module):
    """A block whose layers all act on each sensor channel alone, run entirely on the folded view.

    Folding once at the input and unfolding once at the output keeps the block's elementwise operators (activations,
    residual additions) on the folded view as well. Otherwise the converter places them in a channel-first layout
    between transposes, which costs more than the folding saves.
    """

    def __init__(self, block: nn.Module, D: int):
        super().__init__()
        self.block, self.D = block, D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, c, t, D = x.shape
        h = self.block(x.permute(0, 3, 1, 2).reshape(B, D * c, t, 1))
        return h.reshape(B, D, h.shape[1] // D, h.shape[2]).permute(0, 2, 3, 1)


ELEMENTWISE = (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.GELU, nn.Hardswish, nn.Sigmoid, nn.Identity, nn.Dropout)


def _per_channel(m: nn.Module) -> bool:
    """Layers that act on every sensor channel alone and do not care about the channel count."""
    if isinstance(m, ELEMENTWISE):
        return True
    if isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):  # pooling over time only
        pair = lambda v: v if isinstance(v, tuple) else (v, v)  # noqa: E731
        return pair(m.kernel_size)[1] == 1 and pair(m.stride or m.kernel_size)[1] == 1 and pair(m.padding)[1] == 0
    return False


def _repeat_bn(bn: nn.BatchNorm2d, D: int) -> nn.BatchNorm2d:
    out = nn.BatchNorm2d(D * bn.num_features, eps=bn.eps).eval()
    with torch.no_grad():
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(out, name).copy_(getattr(bn, name).repeat(D))
    return out


def _absorb_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                      conv.dilation, conv.groups, bias=True)
    with torch.no_grad():
        fused.weight.copy_(conv.weight * scale[:, None, None, None])
        bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels)
        fused.bias.copy_((bias - bn.running_mean) * scale + bn.bias)
    return fused


def _set(root: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, module)


def fold_model(model: nn.Module, D: int, example: torch.Tensor) -> tuple[nn.Module, list[str]]:
    """Fold every per-channel temporal convolution of an eval-mode model whose input has D sensor channels.

    Returns the model (changed in place) and the names of the folded convolutions. Convolutions whose input is not
    (B, c, t, D) at run time are left as they are (checked with a forward hook on the example).
    """
    model = model.eval()
    widths: dict[str, int] = {}
    hooks = [m.register_forward_hook(lambda m, i, o, n=n: widths.__setitem__(n, i[0].shape[-1]))
             for n, m in model.named_modules() if foldable(m)]
    with torch.no_grad():
        expected = model(example)
    for h in hooks:
        h.remove()
    targets = [n for n, w in widths.items() if w == D and D > 1]
    if not targets:
        return model, []
    # BatchNorms that consume only such a convolution: find them on the traced graph, or, for models that fx cannot
    # trace (data-dependent control flow), as the next module of an nn.Sequential.
    modules = dict(model.named_modules())
    absorbed = {}
    try:
        graph = torch.fx.symbolic_trace(model).graph
        for node in graph.nodes:
            if node.op == "call_module" and isinstance(modules[node.target], nn.BatchNorm2d):
                src = node.args[0]
                if (isinstance(src, torch.fx.Node) and src.op == "call_module" and src.target in targets
                        and len(src.users) == 1):
                    absorbed[src.target] = node.target
    except torch.fx.proxy.TraceError:
        for name, seq in modules.items():
            if isinstance(seq, nn.Sequential):
                children = list(seq.named_children())
                for (a, _), (b, mb) in zip(children, children[1:]):
                    full = f"{name}.{a}" if name else a
                    if full in targets and isinstance(mb, nn.BatchNorm2d):
                        absorbed[full] = f"{name}.{b}" if name else b
    for name in targets:
        if name in absorbed:
            _set(model, name, _absorb_bn(modules[name], modules[absorbed[name]]))
            _set(model, absorbed[name], nn.Identity())
    # Blocks of per-channel layers only (outermost first) run entirely on the folded view.
    modules = dict(model.named_modules())
    inputs: dict[str, torch.Tensor] = {}
    hooks = [m.register_forward_pre_hook(lambda m, i, n=n: inputs.__setitem__(n, i[0])) for n, m in modules.items() if n]
    with torch.no_grad():
        model(example)
    for h in hooks:
        h.remove()
    done: list[str] = []
    for name, block in modules.items():
        leaves = [(n, m) for n, m in block.named_modules() if not list(m.children())]
        full = lambda n: f"{name}.{n}" if n else name  # noqa: E731
        if (not name or any(name.startswith(d + ".") for d in done) or name in targets or name not in inputs
                or inputs[name].dim() != 4 or inputs[name].shape[-1] != D
                or not any(full(n) in targets for n, _ in leaves)
                or not all(full(n) in targets or isinstance(m, nn.BatchNorm2d) or _per_channel(m) for n, m in leaves)):
            continue
        folded = copy.deepcopy(block)
        for n, m in leaves:
            if full(n) in targets:
                _set(folded, n, RawFoldedConv(m, D))
            elif isinstance(m, nn.BatchNorm2d):
                _set(folded, n, _repeat_bn(m, D))
        candidate = FoldedBlock(folded, D)
        with torch.no_grad():
            try:
                ok = torch.allclose(candidate(inputs[name]), block(inputs[name]), rtol=1e-4, atol=1e-5)
            except RuntimeError:
                ok = False
        if ok:
            _set(model, name, candidate)
            done.append(name)
    covered = [t for t in targets if any(t.startswith(d + ".") for d in done)]
    for name in targets:
        if name not in covered:
            _set(model, name, FoldedConv(dict(model.named_modules())[name], D))
    with torch.no_grad():
        torch.testing.assert_close(model(example), expected, rtol=1e-4, atol=1e-5)
    return model, [f"{n}+{absorbed[n]}" if n in absorbed else n for n in targets] + [f"block {d}" for d in done]
