"""Verify both executable MLIR paths against an independent reference."""

import argparse
import math
from pathlib import Path
import unittest

from cpu import execute, inputs, reference, with_entry_point
from ir import graph, optimize, read_plan


class CPUTests(unittest.TestCase):
    def assert_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for index, (a, e) in enumerate(zip(actual, expected)):
            self.assertTrue(
                math.isclose(a, e, rel_tol=2e-5, abs_tol=2e-6),
                f"element {index}: got {a}, expected {e}",
            )

    def run_graph(self, ir, tensors):
        return execute(with_entry_point(ir, *tensors), self.tool_dir, self.lib_dir)

    def test_cpu_parity(self):
        for rows, width, seed in [(1, 1, 21), (7, 16, 42), (9, 13, 61), (4, 64, 84)]:
            source = graph(rows, width)
            tensors = inputs(rows, width, seed)
            expected = reference(*tensors)
            baseline = self.run_graph(source, tensors)
            self.assert_close(baseline, expected)
            for tile_rows in sorted({1, min(3, rows), rows}):
                with self.subTest(shape=(rows, width), tile_rows=tile_rows):
                    budget = tile_rows * width * 4
                    compiled, remarks = optimize(self.driver, source, budget)
                    self.assertEqual(read_plan(remarks), (tile_rows, budget))
                    fused = self.run_graph(compiled, tensors)
                    self.assert_close(fused, expected)
                    self.assert_close(fused, baseline)

    def test_zero_residual_stays_finite(self):
        rows, width = 7, 16
        x, _, gain = inputs(rows, width, 42)
        skip = [[-value for value in row] for row in x]
        fused, _ = optimize(self.driver, graph(rows, width), 192)
        self.assertEqual(self.run_graph(fused, (x, skip, gain)), [0.0] * (rows * width))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default="build/rms-opt")
    parser.add_argument("--tool-dir", type=Path, default=Path("/usr/lib/llvm-19/bin"))
    parser.add_argument("--lib-dir", type=Path, default=Path("/usr/lib/llvm-19/lib"))
    args = parser.parse_args()
    CPUTests.driver = args.driver
    CPUTests.tool_dir = args.tool_dir
    CPUTests.lib_dir = args.lib_dir
    unittest.main(argv=[__file__])
