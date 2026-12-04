"""Replace chains of TRANSPOSE and RESHAPE that keep the memory order by one RESHAPE, in model_raw.tflite.

litert-torch converts PyTorch's NCHW graph to NHWC by wrapping layout changes in transposes. For MicroHAR's
deployment layout (deploy.py), the switch between (t, D, c) and (t, 1, D * c) is a free reshape in NHWC, but it
arrives as TRANSPOSE -> RESHAPE -> TRANSPOSE. This pass finds every maximal chain of TRANSPOSE / RESHAPE operators
whose intermediate tensors have exactly one consumer, checks numerically that the chain maps every element to the
same flat position (order preserving), and replaces it by a single RESHAPE. The rewritten model must give
bit-identical outputs in the LiteRT interpreter, or the script fails.

Runs in HARena's litert environment:  python fuse_reshapes.py CASE_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import flatbuffers
import numpy as np
import ai_edge_litert.schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

TRANSPOSE, RESHAPE = schema.BuiltinOperator.TRANSPOSE, schema.BuiltinOperator.RESHAPE


def run(content: bytes, x: np.ndarray) -> np.ndarray:
    it = Interpreter(model_content=content, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main(case: Path) -> None:
    raw = (case / "model_raw.tflite").read_bytes()
    model = schema.ModelT.InitFromPackedBuf(raw, 0)
    g = model.subgraphs[0]
    code = lambda op: model.operatorCodes[op.opcodeIndex].builtinCode  # noqa: E731
    const = lambda i: np.frombuffer(bytes(model.buffers[g.tensors[i].buffer].data), dtype=np.int32)  # noqa: E731
    producer = {o: op for op in g.operators for o in op.outputs}
    consumers: dict[int, list] = {}
    for op in g.operators:
        for i in op.inputs:
            consumers.setdefault(i, []).append(op)
    layout = (TRANSPOSE, RESHAPE)

    def single_use(t: int) -> bool:
        return len(consumers.get(t, [])) == 1 and t not in g.outputs

    removed, fused = set(), 0
    for op in list(g.operators):
        if id(op) in removed or code(op) not in layout:
            continue
        # Extend backwards and forwards through single-use layout operators.
        start = op
        while (p := producer.get(start.inputs[0])) is not None and code(p) in layout and single_use(start.inputs[0]):
            start = p
        chain = [start]
        while single_use(chain[-1].outputs[0]):
            nxt = consumers[chain[-1].outputs[0]][0]
            if code(nxt) not in layout:
                break
            chain.append(nxt)
        if len(chain) < 2 or not any(code(o) == RESHAPE for o in chain):
            continue
        src, dst = chain[0].inputs[0], chain[-1].outputs[0]
        x = np.arange(int(np.prod(g.tensors[src].shape))).reshape(g.tensors[src].shape)
        for o in chain:
            x = np.transpose(x, const(o.inputs[1])) if code(o) == TRANSPOSE else x.reshape(g.tensors[o.outputs[0]].shape)
        if not np.array_equal(x.ravel(), np.arange(x.size)):
            continue                                  # a real transpose: keep the chain
        keep = next(o for o in chain if code(o) == RESHAPE)
        shape = np.asarray(g.tensors[dst].shape, dtype=np.int32)
        buf = schema.BufferT()
        buf.data = shape.view(np.uint8).copy()
        model.buffers.append(buf)
        t = schema.TensorT()
        t.shape, t.type, t.buffer = [len(shape)], schema.TensorType.INT32, len(model.buffers) - 1
        t.name = f"fused_shape_{fused}".encode()
        g.tensors.append(t)
        keep.inputs, keep.outputs = [src, len(g.tensors) - 1], [dst]
        opts = schema.ReshapeOptionsT()
        opts.newShape = shape.tolist()
        keep.builtinOptionsType, keep.builtinOptions = schema.BuiltinOptions.ReshapeOptions, opts
        removed |= {id(o) for o in chain if o is not keep}
        fused += 1
    g.operators = [op for op in g.operators if id(op) not in removed]

    # Second pass, for branching chains (a layout tensor that feeds several layers, as in a folded baseline,
    # fold.py): every last layout operator before a layer is rewritten as one RESHAPE from the chain's source if the
    # whole path keeps the memory order, and layout operators that nothing reads any more are dropped.
    producer = {o: op for op in g.operators for o in op.outputs}
    consumers = {}
    for op in g.operators:
        for i in op.inputs:
            consumers.setdefault(i, []).append(op)
    reshape_code = next((k for k, c in enumerate(model.operatorCodes) if c.builtinCode == RESHAPE), None)
    for leaf in list(g.operators):
        if code(leaf) not in layout or reshape_code is None:
            continue
        if any(code(c) in layout for c in consumers.get(leaf.outputs[0], [])):
            continue                                  # not the last layout operator of its path
        path = [leaf]
        while (p := producer.get(path[0].inputs[0])) is not None and code(p) in layout:
            path.insert(0, p)
        if len(path) < 2:
            continue
        src, dst = path[0].inputs[0], leaf.outputs[0]
        x = np.arange(int(np.prod(g.tensors[src].shape))).reshape(g.tensors[src].shape)
        for o in path:
            x = np.transpose(x, const(o.inputs[1])) if code(o) == TRANSPOSE else x.reshape(g.tensors[o.outputs[0]].shape)
        if not np.array_equal(x.ravel(), np.arange(x.size)):
            continue
        shape = np.asarray(g.tensors[dst].shape, dtype=np.int32)
        buf = schema.BufferT()
        buf.data = shape.view(np.uint8).copy()
        model.buffers.append(buf)
        t = schema.TensorT()
        t.shape, t.type, t.buffer = [len(shape)], schema.TensorType.INT32, len(model.buffers) - 1
        t.name = f"fused_shape_{fused}".encode()
        g.tensors.append(t)
        leaf.opcodeIndex, leaf.inputs = reshape_code, [src, len(g.tensors) - 1]
        opts = schema.ReshapeOptionsT()
        opts.newShape = shape.tolist()
        leaf.builtinOptionsType, leaf.builtinOptions = schema.BuiltinOptions.ReshapeOptions, opts
        fused += 1
    while True:                                       # drop layout operators whose output nothing reads
        read = {i for op in g.operators for i in op.inputs} | set(g.outputs)
        dead = [op for op in g.operators if code(op) in layout and op.outputs[0] not in read]
        if not dead:
            break
        g.operators = [op for op in g.operators if op not in dead]

    # Drop tensors nothing refers to any more.
    used = sorted({i for op in g.operators for i in [*op.inputs, *op.outputs] if i >= 0} | set(g.inputs) | set(g.outputs))
    index = {old: new for new, old in enumerate(used)}
    g.tensors = [g.tensors[i] for i in used]
    for op in g.operators:
        op.inputs = [index[i] if i >= 0 else i for i in op.inputs]
        op.outputs = [index[i] for i in op.outputs]
    g.inputs, g.outputs = [index[i] for i in g.inputs], [index[i] for i in g.outputs]
    for sig in model.signatureDefs or []:
        for entry in [*(sig.inputs or []), *(sig.outputs or [])]:
            entry.tensorIndex = index[entry.tensorIndex]

    # Drop operator codes nothing uses any more (each registered kernel costs flash).
    used_codes = sorted({op.opcodeIndex for sub in model.subgraphs for op in sub.operators or []})
    code_index = {old: new for new, old in enumerate(used_codes)}
    model.operatorCodes = [model.operatorCodes[i] for i in used_codes]
    for sub in model.subgraphs:
        for op in sub.operators or []:
            op.opcodeIndex = code_index[op.opcodeIndex]

    builder = flatbuffers.Builder(len(raw) + 4096)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    out = bytes(builder.Output())
    x = np.load(case / "input.npy")
    if not np.array_equal(run(out, x), run(raw, x)):
        raise SystemExit("fusing the layout operators changed the model output")
    (case / "model_raw.tflite").write_bytes(out)
    meta = json.loads((case / "export.json").read_text())
    meta["layout_fusion"] = f"{fused} TRANSPOSE/RESHAPE chains -> RESHAPE (mcu/tflm/fuse_reshapes.py), output bit-identical"
    (case / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["layout_fusion"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
