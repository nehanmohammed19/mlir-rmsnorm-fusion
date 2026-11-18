"""Build small static test graphs from the checked-in Linalg example."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "residual-rmsnorm.mlir"


def graph(rows=7, width=16):
    return (
        EXAMPLE.read_text()
        .replace("tensor<7x16xf32>", "tensor<ROWxWIDTHxf32>")
        .replace("tensor<7xf32>", "tensor<ROWxf32>")
        .replace("tensor<16xf32>", "tensor<WIDTHxf32>")
        .replace("ROW", str(rows))
        .replace("WIDTH", str(width))
        .replace("constant 16.0 : f32", f"constant {width}.0 : f32")
    )


def invoke(command, source=None):
    run = subprocess.run(
        [str(arg) for arg in command],
        input=source,
        text=True,
        capture_output=True,
    )
    if run.returncode:
        raise RuntimeError(f"Command failed: {' '.join(map(str, command))}\n{run.stderr}{run.stdout}")
    return run.stdout, run.stderr


def optimize(driver, source, budget):
    pipeline = (
        "builtin.module(func.func(fuse-residual-rmsnorm"
        f"{{scratch-bytes={budget} report=true}}))"
    )
    return invoke([driver, f"--pass-pipeline={pipeline}"], source)


def read_plan(remarks):
    match = re.search(r"rmsnorm fused: tile_rows=(\d+) scratch_bytes=(\d+)", remarks)
    return tuple(map(int, match.groups())) if match else None
