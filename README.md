# Memory-aware RMSNorm fusion in MLIR

A C++ MLIR pass fuses residual addition and RMSNorm into a tiled loop nest. It
uses a configurable byte budget to choose how many complete residual rows to
stage at once. The result runs on CPU through MLIR's LLVM lowering pipeline.

## Two budgets, one graph

The [example](examples/residual-rmsnorm.mlir) starts with three Linalg operations
on a 7 × 16 FP32 input. The pass replaces the full residual tensor and
row-sum tensor with a reusable residual tile and a scalar accumulator per row.

| Residual scratch budget | Rows per tile | Scratch allocation | Tile lengths |
| ---: | ---: | ---: | --- |
| 64 B | 1 | 64 B | 1 + 1 + 1 + 1 + 1 + 1 + 1 |
| 192 B | 3 | 192 B | 3 + 3 + 1 |
| 63 B | Fusion skipped | — | — |

### Build and run

On Ubuntu 24.04, install CMake, a C++17 compiler, Ninja, Python 3, and the
LLVM/MLIR 19 packages.

```sh
sudo apt-get install cmake g++ ninja-build python3 llvm-19-dev libmlir-19-dev mlir-19-tools
cmake -S . -B build -G Ninja -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python3 scripts/demo.py
diff -u out/demo/fused-64.mlir out/demo/fused-192.mlir
```

The optimizer also accepts standard `mlir-opt` arguments. Run a single pass
with planning remarks using the following command.

```sh
build/rms-opt examples/residual-rmsnorm.mlir \
  --pass-pipeline='builtin.module(func.func(fuse-residual-rmsnorm{scratch-bytes=192 report=true}))'
```

## How the pass works

- The matcher checks the Linalg indexing maps, iterators, shapes and scalar
  operations. It accepts static row-major FP32 tensor graphs with a sum of
  squares, a positive constant epsilon and a per-channel scale. It skips graphs
  with external users of either intermediate.
- The planner divides the budget by the FP32 bytes per row and caps the result
  at the input height. It keeps the hidden dimension intact and leaves the
  original graph in place when a single row exceeds the budget.
- The emitter stages each residual tile, reduces each row in column order, and
  writes normalized values to the destination. It clones the matched scalar
  arithmetic so that the rewrite preserves operation order and attributes.
- CPU tests lower both paths to LLVM, execute them on four shapes under
  different budgets and compare outputs to an independent Python reference.
  Tests also cover partial tiles, shared intermediates and a zero residual.

## Estimated residual traffic

![Estimated external residual traffic across the scratch budget sweep](results/traffic.svg)

The sweep verifies 30 compiler plans across three shapes and ten budgets. For a
128 × 576 workload, a 4 KiB budget produces a 2.25 KiB scratch tile in place of
a 288 KiB full residual intermediate. The model counts one residual write and
two reads per element. Fusion shifts those transfers into the software
scratchpad. The estimate covers residual traffic exclusively and excludes
inputs, outputs, row sums, cache behavior and spills. It describes logical
storage classes. The CPU executable uses host memory, and accelerator
placement, bandwidth and latency are outside the experiment.

```sh
python3 scripts/sweep.py
python3 scripts/plot.py out/sweep.csv out/traffic.svg
```

[Sweep data](results/sweep.csv) ·
[MLIR Linalg dialect](https://mlir.llvm.org/docs/Dialects/Linalg/) ·
[CUDA inference runtime that motivated the example](https://github.com/nehanmohammed19/cuda-inference-serving-runtime)
