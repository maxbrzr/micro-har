"""Which activation tensors set the peak RAM of each full TFLM deployment (mcu/tflm_results/<out>/artifacts).

TFLM keeps weights in flash and plans every activation tensor in the tensor arena for its lifetime, from the operator
that writes it to the last operator that reads it (the graph input from the start, the output to the end). For each
deployed int8 model.tflite, this script finds the operator at which the live activations are largest, the tensors
live there, and their total size. The measured arena (`tensor_arena_used_bytes`) adds the kernels' scratch buffers,
the interpreter's per-tensor and per-operator structures (e.g. per-channel requantization parameters), and any
fragmentation of TFLM's greedy planner. Writes mcu/tflm_results/<out>/peak_tensors.csv.

Runs in HARena's litert environment (flatbuffer schema):

    ../harena-benchmarking/MCUBenchmarkTFLITE/.venv-litert/bin/python mcu/tflm/peak_tensors.py --out main
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import ai_edge_litert.schema_py_generated as schema

HERE = Path(__file__).resolve().parent
SIZE = {schema.TensorType.INT8: 1, schema.TensorType.UINT8: 1, schema.TensorType.INT16: 2,
        schema.TensorType.INT32: 4, schema.TensorType.FLOAT32: 4, schema.TensorType.INT64: 8,
        schema.TensorType.BOOL: 1}
OPS = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}


def peak(path: Path) -> dict:
    model = schema.ModelT.InitFromPackedBuf(path.read_bytes(), 0)
    g = model.subgraphs[0]
    const = lambda t: model.buffers[g.tensors[t].buffer].data is not None and len(model.buffers[g.tensors[t].buffer].data) > 0  # noqa: E731
    nbytes = lambda t: int(np.prod(g.tensors[t].shape)) * SIZE[g.tensors[t].type]  # noqa: E731
    n = len(g.operators)
    first, last = {}, {}
    for t in g.inputs:
        first[t] = 0
    for i, op in enumerate(g.operators):
        for t in op.outputs:
            first.setdefault(t, i)
        for t in op.inputs:
            if t >= 0 and not const(t):
                last[t] = i
    for t in g.outputs:
        last[t] = n - 1
    live = {t for t in first if t in last}
    code = lambda i: OPS.get(model.operatorCodes[g.operators[i].opcodeIndex].builtinCode, "?")  # noqa: E731
    sizes = [sum(nbytes(t) for t in live if first[t] <= i <= last[t]) for i in range(n)]

    def describe(at: int) -> str:
        tensors = sorted((t for t in live if first[t] <= at <= last[t]), key=nbytes, reverse=True)
        return "; ".join(f"{"x".join(str(int(d)) for d in g.tensors[t].shape)}={nbytes(t)}" for t in tensors)

    at = int(np.argmax(sizes))
    # HARena's firmware feeds a float32 window: the first QUANTIZE holds the float input and its int8 copy. The
    # int8 peak is the largest live set after that, i.e. what the network's own activations need.
    start = 1 if code(0) == "QUANTIZE" and g.tensors[g.inputs[0]].type == schema.TensorType.FLOAT32 else 0
    at8 = start + int(np.argmax(sizes[start:]))
    return dict(peak_bytes=sizes[at], op_index=at, n_ops=n, op=code(at), tensors=describe(at),
                float_input_bytes=nbytes(g.inputs[0]) if start else 0,
                int8_peak_bytes=sizes[at8], int8_op_index=at8, int8_op=code(at8), int8_tensors=describe(at8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="main")
    a = ap.parse_args()
    root = HERE.parents[0] / "tflm_results" / a.out
    rows = []
    for case in sorted((root / "artifacts").glob("*/*/window_3s")):
        model, ds = case.parts[-3], case.parts[-2]
        result = root / "experiments" / model / f"{ds}.json"
        if not (case / "model.tflite").exists() or not result.exists():
            continue
        r = json.loads(result.read_text())
        arena = (r.get("memory") or {}).get("tensor_arena_used_bytes")
        p = peak(case / "model.tflite")
        rows.append(dict(model=model, dataset=ds, status=r["status"], arena_bytes=arena, **p))
        print(f"{model:17s} {ds:12s} peak {p['peak_bytes']:8d} at {p['op']:12s} int8 peak {p['int8_peak_bytes']:8d} at "
              f"{p['int8_op']:14s} {p['int8_op_index']:4d}/{p['n_ops']:<5d} arena {arena}")
    with (root / "peak_tensors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"rows": len(rows), "csv": str(root / "peak_tensors.csv")}))


if __name__ == "__main__":
    main()
