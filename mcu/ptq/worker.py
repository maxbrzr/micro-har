"""Post-training int8 quantization of trained fold models, evaluated on the fold's test windows.

Runs in HARena's litert environment (MCUBenchmarkTFLITE/.venv-litert) with micro-har's src on PYTHONPATH, called by
mcu/ptq/run.py once per fold. For every model of the fold, the same export as the board deployments
(mcu/tflm/export_case.py, with the trained checkpoint instead of seeded weights):

    MicroHAR    deployment layout (deploy.py), BatchNorm folded
    baselines   as released, with HARena's portable lowerings (global max pool -> amax, LocalResponseNorm)

then litert-torch, AI Edge Quantizer static int8 with per-channel weights and FP32 graph input/output (HARena's
quantize_tflite.py recipe), calibrated on training windows of the fold instead of random ones. The int8 model runs
on every test window in the LiteRT interpreter (builtin kernels, as HARena's host parity check). TFLM with CMSIS-NN
uses the same integer arithmetic, with rare rounding differences of one output step.

    <job>/data.npz    calibration (N, T, D), test (M, T, D) float32
    <job>/jobs.json   [{"model", "checkpoint", "T", "D", "K"}]
    writes <job>/<model>.npz: int8 and float predictions, float32-TFLite predictions, timings
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tflm"))
HARENA = HERE.parents[2] / "harena-benchmarking"
sys.path.insert(0, str(HARENA))

from deploy import MicroHARDeploy  # noqa: E402

from micro_har.registry import build_model  # noqa: E402


CONVERSION_CHECK = 200  # windows on which the float32 TFLite model is compared with PyTorch


def export(name: str, checkpoint: Path, T: int, D: int, K: int, example: torch.Tensor) -> tuple[torch.nn.Module, torch.nn.Module]:
    trained = build_model(name, T, D, K)
    trained.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    trained.eval()
    with torch.no_grad():
        expected = trained(example)
        if name == "micro-har" or name.startswith("micro-har+"):
            model = MicroHARDeploy(trained).eval()
            torch.testing.assert_close(model(example), expected, rtol=1e-4, atol=1e-4)
        else:
            from MCUBenchmark.executorch_nrf5340.operator_lowering import lower_portable_operators
            exported, _ = lower_portable_operators(torch.export.export(trained, (example,)), example)
            model = exported.module()
            torch.testing.assert_close(model(example), expected, rtol=1e-4, atol=1e-4)
    return trained, model


def quantize(float_model: bytes, calibration: np.ndarray) -> bytes:
    """HARena's quantize_tflite.py recipe: static int8, per-channel weights, FP32 graph input and output."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    from ai_edge_quantizer import algorithm_manager, qtyping, quantizer, recipe_manager

    interpreter = Interpreter(model_content=float_model,
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    signature, details = next(iter(interpreter.get_signature_list().items()))
    input_name = details["inputs"][0]
    model_quantizer = quantizer.Quantizer(float_model)
    manager = recipe_manager.RecipeManager()
    manager.add_static_config(regex=".*", operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                              activation_num_bits=8, weight_num_bits=8,
                              weight_granularity=qtyping.QuantGranularity.CHANNELWISE)
    for boundary in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):
        manager.add_quantization_config(regex=".*", operation_name=boundary,
                                        algorithm_key=algorithm_manager.AlgorithmName.NO_QUANTIZE)
    model_quantizer.load_quantization_recipe(manager.get_quantization_recipe())
    stats = model_quantizer.calibrate({signature: [{input_name: w[None]} for w in calibration]}, num_threads=1)
    return bytes(model_quantizer.quantize(stats).quantized_model)


def predict(model_bytes: bytes, x: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interpreter = Interpreter(model_content=model_bytes,
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    preds = np.empty(len(x), dtype=np.int64)
    for i, window in enumerate(x):
        interpreter.set_tensor(inp["index"], window[None].astype(np.float32))
        interpreter.invoke()
        preds[i] = int(np.argmax(interpreter.get_tensor(out["index"])[0]))
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    data = np.load(args.job / "data.npz")
    calibration, test = data["calibration"], data["test"]
    import litert_torch

    for job in json.loads((args.job / "jobs.json").read_text()):
        try:
            run_job(job, calibration, test, args.job, litert_torch)
        except Exception as e:  # the other models of the fold still run, the driver reports the missing one
            print(f"FAILED {job['model']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def run_job(job: dict, calibration: np.ndarray, test: np.ndarray, out: Path, litert_torch) -> None:
    name, T, D, K = job["model"], job["T"], job["D"], job["K"]
    times = {}
    start = time.perf_counter()
    example = torch.from_numpy(calibration[:1])
    trained, model = export(name, Path(job["checkpoint"]), T, D, K, example)
    with torch.no_grad():
        float_preds = np.concatenate([trained(torch.from_numpy(test[i:i + 256])).argmax(1).numpy()
                                      for i in range(0, len(test), 256)])
    times["export"] = time.perf_counter() - start
    start = time.perf_counter()
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        float_tflite = litert_torch.convert(model, (example,)).model_content()
        int8_tflite = quantize(bytes(float_tflite), calibration)
    times["convert_quantize"] = time.perf_counter() - start
    start = time.perf_counter()
    int8_preds = predict(int8_tflite, test)
    times["int8_inference"] = time.perf_counter() - start
    # Conversion check: the float32 TFLite model on the first windows must predict as PyTorch does, so that any
    # change in the int8 predictions comes from quantization, not from the export.
    n = min(len(test), CONVERSION_CHECK)
    fp32_agree = float(np.mean(predict(bytes(float_tflite), test[:n]) == float_preds[:n]))
    np.savez(out / f"{name}.npz", int8=int8_preds, float=float_preds, fp32_tflite_agree=fp32_agree,
             int8_bytes=len(int8_tflite), times=json.dumps(times))
    print(json.dumps({"model": name, "agree": float(np.mean(int8_preds == float_preds)), "fp32_tflite_agree": fp32_agree,
                      **times}), flush=True)


if __name__ == "__main__":
    main()
