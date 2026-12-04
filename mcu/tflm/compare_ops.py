"""Compare the operator lists of the latency model (micro_har.latency) with the actual int8 TFLite exports.

For MicroHAR, LITEWAY-Light, and CNN-HAR on every paper dataset, counts the operators of each type in the deployed
model.tflite and the MACs of its convolutions and fully connected layers (from the tensor shapes), and compares both
with the operator list the latency model predicts from. Operators the latency model does not list (QUANTIZE at the
input, DEQUANTIZE at the output, RESHAPE, PAD, ...) are reported separately: they belong to the export, not the
architecture. Runs in HARena's litert environment (flatbuffer schema):

    ../harena-benchmarking/MCUBenchmarkTFLITE/.venv-litert/bin/python mcu/tflm/compare_ops.py --out main
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import ai_edge_litert.schema_py_generated as schema

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from micro_har import latency  # noqa: E402
from micro_har.benchmark import DATASETS  # noqa: E402

OPS = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}
KIND = {"CONV_2D": "CONV", "DEPTHWISE_CONV_2D": "DW", "FULLY_CONNECTED": "FC", "ADD": "ADD", "MUL": "MUL",
        "MAX_POOL_2D": "MAXPOOL", "AVERAGE_POOL_2D": "AVGPOOL", "REDUCE_MAX": "REDUCEMAX", "TRANSPOSE": "TRANSPOSE",
        "SOFTMAX": "SOFTMAX", "LEAKY_RELU": "LEAKYRELU", "ELU": "LUT", "GELU": "LUT", "MEAN": "AVGPOOL"}
MODELS = {  # artifact directory -> latency-model operator list
    "micro-har+full_mix=true,stem1_linear=false": lambda d: latency.micro_har_ops(d.T, d.C, d.K, full_mix=True),
    "liteway-light": lambda d: latency.liteway_ops(d.T, d.C, d.K, fold=False),
    "cnn-har": lambda d: latency.cnn_har_ops(d.T, d.C, d.K),
    # LITEWAY-Light in the folded layout as deployed (export_case.py, fold.py), against the latency model's
    # deployment layout (fold=True).
    "liteway-light-fold": lambda d: latency.liteway_ops(d.T, d.C, d.K, fold=True),
}


def tflite_ops(path: Path) -> tuple[Counter, Counter, int]:
    """(counts of latency-model kinds, counts of other operators, MACs of CONV/DW/FC)."""
    m = schema.ModelT.InitFromPackedBuf(path.read_bytes(), 0)
    g = m.subgraphs[0]
    shape = lambda t: [int(x) for x in g.tensors[t].shape]  # noqa: E731
    kinds, other, macs = Counter(), Counter(), 0
    for op in g.operators:
        name = OPS.get(m.operatorCodes[op.opcodeIndex].builtinCode, "?")
        out = shape(op.outputs[0])
        if name == "CONV_2D":
            _, kh, kw, cin = shape(op.inputs[1])
            macs += int(np.prod(out)) * kh * kw * cin
        elif name == "DEPTHWISE_CONV_2D":
            _, kh, kw, _ = shape(op.inputs[1])
            macs += int(np.prod(out)) * kh * kw
        elif name == "FULLY_CONNECTED":
            macs += int(np.prod(out)) * shape(op.inputs[1])[1]
        if name in KIND:
            kinds[KIND[name]] += 1
        else:
            other[name] += 1
    return kinds, other, macs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="main")
    a = ap.parse_args()
    art = HERE.parent / "tflm_results" / a.out / "artifacts"
    rows = []
    for model, ops_of in MODELS.items():
        for d in DATASETS:
            path = art / model / d.id / "window_3s" / "model.tflite"
            if not path.exists():
                continue
            kinds, other, macs = tflite_ops(path)
            ops = ops_of(d)
            pred = Counter(o.kind for o in ops)
            pmacs = sum(o.macs for o in ops)
            rows.append(dict(model=model, dataset=d.id, match=kinds == pred, macs=macs, macs_model=pmacs,
                             n_ops=sum(kinds.values()) + sum(other.values()),
                             missing=dict(pred - kinds), extra=dict(kinds - pred), export_only=dict(other)))
            r = rows[-1]
            print(f"{model[:24]:24s} {d.id:13s} kinds {'ok ' if r['match'] else 'DIFF'} MACs {macs / pmacs:.4f}"
                  + (f"  missing {r['missing']}" if r["missing"] else "") + (f"  extra {r['extra']}" if r["extra"] else "")
                  + f"  export-only {r['export_only']}")
    out = HERE.parent / "results" / "tflite_ops_check.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
