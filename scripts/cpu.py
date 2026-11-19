"""Run tensor IR by lowering it through the upstream MLIR CPU toolchain."""

import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from ir import invoke


def inputs(rows, width, seed):
    rng = random.Random(seed)
    x = [[rng.uniform(-5, 5) for _ in range(width)] for _ in range(rows)]
    skip = [[rng.uniform(-5, 5) for _ in range(width)] for _ in range(rows)]
    gain = [rng.uniform(-2, 2) for _ in range(width)]
    return x, skip, gain


def reference(x, skip, gain):
    expected = []
    for row, residual in zip(x, skip):
        added = [a + b for a, b in zip(row, residual)]
        rms = math.sqrt(math.fsum(value * value for value in added) / len(added) + 1e-5)
        expected.extend(value * weight / rms for value, weight in zip(added, gain))
    return expected


def dense(values):
    if isinstance(values, list):
        return "[" + ", ".join(dense(child) for child in values) + "]"
    return f"{values:.9e}"


def with_entry_point(source, x, skip, gain):
    rows, width = len(x), len(gain)
    matrix, weights = f"tensor<{rows}x{width}xf32>", f"tensor<{width}xf32>"
    # rms-opt wraps its output in a module. Put the harness in that module,
    # and let mlir-opt create an implicit module for the original example.
    before, after = source, ""
    if any(line.startswith("module {") for line in source.splitlines()):
        before, _ = source.rsplit("}", 1)
        after = "}"
    return before + f"""
  func.func private @printF32(f32)
  func.func private @printNewline()
  func.func @main() {{
    %x = arith.constant dense<{dense(x)}> : {matrix}
    %skip = arith.constant dense<{dense(skip)}> : {matrix}
    %gain = arith.constant dense<{dense(gain)}> : {weights}
    %result = func.call @residual_rmsnorm(%x, %skip, %gain) :
      ({matrix}, {matrix}, {weights}) -> {matrix}
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %rows = arith.constant {rows} : index
    %width = arith.constant {width} : index
    scf.for %row = %c0 to %rows step %c1 {{
      scf.for %col = %c0 to %width step %c1 {{
        %value = tensor.extract %result[%row, %col] : {matrix}
        func.call @printF32(%value) : (f32) -> ()
        func.call @printNewline() : () -> ()
      }}
    }}
    return
  }}
""" + after


def execute(source, tool_dir, lib_dir):
    llvm_ir, _ = invoke(
        [
            tool_dir / "mlir-opt",
            "--canonicalize",
            "--empty-tensor-to-alloc-tensor",
            "--one-shot-bufferize=bufferize-function-boundaries",
            "--convert-linalg-to-loops",
            "--convert-scf-to-cf",
            "--expand-strided-metadata",
            "--convert-math-to-llvm",
            "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm",
            "--convert-func-to-llvm",
            "--convert-cf-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        source,
    )
    with TemporaryDirectory() as temp:
        path = Path(temp) / "cpu.mlir"
        path.write_text(llvm_ir)
        output, _ = invoke(
            [
                tool_dir / "mlir-cpu-runner",
                path,
                "-e",
                "main",
                "-entry-point-result=void",
                f"-shared-libs={lib_dir / 'libmlir_c_runner_utils.so'}",
            ]
        )
    return [float(line) for line in output.splitlines()]
