"""Measure nano-har models as full TFLite Micro deployments on the nRF5340, with HARena's TFLM pipeline.

HARena (harena-benchmarking/MCUBenchmarkTFLITE) quantizes to int8 (AI Edge Quantizer, static, per-channel),
checks the model on a host build of TFLM, builds the firmware (TFLM + CMSIS-NN, -Os, 128 MHz) and measures
latency (DWT cycles), tensor arena, static RAM, stack, and flash on the board. This script swaps only the export
step: export_case.py (our models, our dataset shapes) and fuse_reshapes.py (layout chains -> RESHAPE).
Run with HARena's main environment:

    ../harena-benchmarking/.venv/bin/python mcu/tflm/run.py --models micro-har liteway-light --datasets hapt
    (--build-only checks flash fit without the board)

Results: mcu/tflm_results/<out>/experiments/<model>/<dataset>.json and artifacts/ (tflite, logs, device JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NANO_HAR = HERE.parents[1]
HARENA = Path(os.environ.get("HARENA", NANO_HAR.parent / "harena-benchmarking")).resolve()
sys.path.insert(0, str(HARENA))
sys.path.insert(0, str(NANO_HAR / "src"))
os.environ["PYTHONPATH"] = str(NANO_HAR / "src")  # for the litert subprocesses

import scripts.run_nrf5340_tflite_models as tflm  # noqa: E402

from nano_har.benchmark import DATASETS  # noqa: E402

TFLM_DIR = HARENA / "MCUBenchmarkTFLITE"
CONSTRUCTION = "nano_har.registry.build_model (mcu/tflm/export_case.py)"
_run_command = tflm.run_command


BUILD_TYPE = "MinSizeRel"  # HARena's protocol (-Os); --build-type Release gives -O3 for a sensitivity check


def run_command(command, log, timeout=600):
    """HARena's run_command, with the export step replaced by ours."""
    command = [f"-DCMAKE_BUILD_TYPE={BUILD_TYPE}" if str(c) == "-DCMAKE_BUILD_TYPE=MinSizeRel" else c for c in command]
    if len(command) > 1 and str(command[1]).endswith("export_tflite.py"):
        case = Path(command[command.index("--output") + 1])
        _run_command([command[0], HERE / "export_case.py", *command[2:]], log, timeout)
        _run_command([command[0], HERE / "fuse_reshapes.py", case], case / "fuse.log", timeout)
        return None
    return _run_command(command, log, timeout)


tflm.run_command = run_command
tflm.CONSTRUCTION = CONSTRUCTION


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["micro-har", "micro-har-direct", "liteway-light"])
    ap.add_argument("--datasets", nargs="+", default=["wisdm", "hapt", "uci_har", "pamap2"])
    ap.add_argument("--out", default="nano_har")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--build-type", choices=["MinSizeRel", "Release"], default="MinSizeRel")
    a = ap.parse_args()
    global BUILD_TYPE
    BUILD_TYPE = a.build_type
    out = NANO_HAR / "mcu" / "tflm_results" / a.out
    toolchain = sorted((Path.home() / "opt").glob("arm-gnu-toolchain-14.3.rel1-*-arm-none-eabi"))[-1]
    args = argparse.Namespace(
        output_dir=out, runs=a.runs, precision="int8", onnx_fallback=False, build_only=a.build_only,
        litert_python=(TFLM_DIR / ".venv-litert/bin/python").absolute(), onnx2tf_python=TFLM_DIR / ".venv-convert/bin/python",
        tflm_source=Path.home() / "Github/tflite-micro", tflm_tree=TFLM_DIR / "build/tflm-tree",
        nrfx_source=Path.home() / "opt/nrfx", arm_toolchain=toolchain,
        jlink=tflm.default_tool("JLinkExe", "/Applications/SEGGER/JLink*/JLinkExe"), serial="1050064021",
        build_dir=TFLM_DIR / f"build/firmware_nano_har_{a.build_type}", case_timeout=3600, host_timeout=600)
    args.settings = tflm.build_settings(args)
    by_id = {d.id: d for d in DATASETS}
    for model in a.models:
        for ds_id in a.datasets:
            ds = by_id[ds_id]
            path = out / "experiments" / model / f"{ds_id}.json"
            if path.exists() and not a.recompute:
                print(f"skip {model} {ds_id}")
                continue
            cell = dict(model=model, dataset=ds_id, window_seconds=3.0, ts_len=ds.T, num_sensors=ds.C,
                        num_classes=ds.K, model_kind="deep", runtime="TFLite Micro", converter="litert-torch",
                        precision="INT8_STATIC")
            cell = tflm.run_case(cell, args)
            tflm.write_json(path, cell)
            mem = cell.get("memory") or {}
            print(f"{model:17s} {ds_id:10s} {cell['status']:28s} mean {cell.get('mean_ms')} ms  "
                  f"arena {mem.get('tensor_arena_used_bytes')}  flash {cell.get('flash_bytes')}  "
                  f"{str(cell.get('error', ''))[-300:]}")
    print(json.dumps({"results": str(out)}))


if __name__ == "__main__":
    main()
