"""Export one micro-har model to TFLite with litert-torch, as HARena's export_tflite.py does for its models.

Runs in HARena's litert environment with micro-har on the path (see run.py). Writes the files that HARena's
quantize_tflite.py and finalize_tflite.py expect: model_raw.tflite, input.npy, expected.npy, calibration.npy, and
export.json. Weights are seeded and untrained (latency and memory do not depend on them), BatchNorm statistics are
the initial ones.

    micro-har         MicroHAR in the deployment layout (deploy.py)
    micro-har-direct  MicroHAR exported directly from the training module (per-channel layout, REDUCE_MAX)
    liteway-light     LITEWAY-Light as released (micro_har.baselines)
    liteway, tinierhar, cnn-har, tinyhar, mlp-har   the other neural baselines as released (micro_har.baselines)
    <baseline>-fold   the baseline in the folded layout where it applies (fold.py): every per-channel temporal
                      convolution runs on the folded view, the rest of the model is unchanged

Baselines go through HARena's equivalent lowerings (global adaptive max pool -> amax, LocalResponseNorm channel
average -> slices and adds), as HARena does, because TFLite has no builtin for the original operators.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from deploy import MicroHARDeploy  # noqa: E402
from fold import fold_model  # noqa: E402

from micro_har.model import count_parameters  # noqa: E402
from micro_har.registry import build_model  # noqa: E402

CONSTRUCTION = "micro_har.registry.build_model (mcu/tflm/export_case.py)"
BASELINES = ("liteway-light", "liteway", "tinierhar", "cnn-har", "tinyhar", "mlp-har")
MODELS = ("micro-har", "micro-har-direct", *BASELINES, *(f"{b}-fold" for b in BASELINES))
HARENA = Path(__file__).resolve().parents[3] / "harena-benchmarking"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--model", required=True,
                    help=f"{', '.join(MODELS)}, micro-har+<options> (deployment layout), or micro-har-direct+<options>")
parser.add_argument("--ts-len", type=int, required=True)
parser.add_argument("--num-sensors", type=int, required=True)
parser.add_argument("--num-classes", type=int, required=True)
args = parser.parse_args()
if args.model not in MODELS and not args.model.startswith(("micro-har+", "micro-har-direct+")):
    parser.error(f"unknown model {args.model}")
args.output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(42)
T, D, K = args.ts_len, args.num_sensors, args.num_classes
config = dict(ts_len=T, num_sensors=D, num_classes=K)

folded = args.model.endswith("-fold") and not args.model.startswith("micro-har")
direct = args.model.startswith("micro-har-direct")  # the training module as is, without the deployment layout
spec = args.model.replace("micro-har-direct", "micro-har", 1) if direct else args.model.removesuffix("-fold") if folded else args.model
deployed = not direct and (spec == "micro-har" or spec.startswith("micro-har+"))
trained = build_model(spec, T, D, K).eval()
parameters = count_parameters(trained)  # before folding, which repeats the per-channel weights
model = MicroHARDeploy(trained).eval() if deployed else trained
inputs = torch.randn(1, T, D)
folded_layers = []
if folded:
    model, folded_layers = fold_model(model, D, inputs)  # checks that the outputs stay the same
lowerings = []
with torch.no_grad():
    expected = model(inputs)
    torch.testing.assert_close(expected, trained(inputs), rtol=1e-4, atol=1e-5)
    if not args.model.startswith("micro-har"):
        sys.path.insert(0, str(HARENA))
        from MCUBenchmark.executorch_nrf5340.operator_lowering import lower_portable_operators
        exported, lowerings = lower_portable_operators(torch.export.export(model, (inputs,)), inputs)
        model = exported.module()
        torch.testing.assert_close(model(inputs), expected, rtol=1e-4, atol=1e-5)

meta = dict(model=args.model, config=config, weights="seeded_random_not_trained", seed=42, input="randn window",
            torch_version=torch.__version__, converter="litert-torch",
            converter_version=importlib.metadata.version("litert-torch"), construction_method=CONSTRUCTION,
            architecture_overrides={}, parameters=parameters, folded_layers=folded_layers, precision="FP32",
            output_validation="fp32_reference_parity", stochastic_operators=[], architecture_repr=repr(trained),
            operator_lowerings=lowerings)

import litert_torch  # noqa: E402

log = io.StringIO()
with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    edge_model = litert_torch.convert(model, (inputs,))
(args.output / "convert.log").write_text(log.getvalue())
edge_model.export(str(args.output / "model_raw.tflite"))
np.save(args.output / "input.npy", inputs.numpy())
np.save(args.output / "expected.npy", expected.numpy())
# Calibration as in HARena: the benchmark window plus 15 seeded random windows (latency only, no accuracy claim).
generator = torch.Generator().manual_seed(1234)
calibration = [inputs] + [torch.randn(inputs.shape, generator=generator) * 0.5 for _ in range(15)]
np.save(args.output / "calibration.npy", torch.cat(calibration).numpy())
meta.update(export_status="converted", expected=expected.flatten().tolist())
(args.output / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps({k: meta[k] for k in ("model", "config", "parameters")}))
