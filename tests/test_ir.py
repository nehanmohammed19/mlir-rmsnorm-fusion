"""Exercise both rewrite legality and its emitted scratch allocation."""

import argparse
import unittest

from ir import graph, optimize, read_plan


class RewriteTests(unittest.TestCase):
    def test_tile_sizes(self):
        source = graph()
        for budget, expected_rows in [(64, 1), (199, 3), (448, 7), (4096, 7)]:
            with self.subTest(budget=budget):
                result, remarks = optimize(self.driver, source, budget)
                self.assertEqual(read_plan(remarks), (expected_rows, expected_rows * 64))
                self.assertIn(f"memref<{expected_rows}x16xf32>", result)
                self.assertEqual(result.count("memref.alloc("), 1)
                self.assertEqual(result.count("memref.dealloc"), 1)
                self.assertIn("arith.minsi", result)
                self.assertNotIn("linalg.generic", result)

    def test_one_row_does_not_fit(self):
        for budget in (0, 63):
            with self.subTest(budget=budget):
                result, remarks = optimize(self.driver, graph(), budget)
                self.assertEqual(result.count("linalg.generic"), 3)
                self.assertIn("one residual row exceeds scratch budget", remarks)
                self.assertNotIn("memref.alloc", result)

    def test_shared_intermediates(self):
        for intermediate, shape in (("%residual", "7x16"), ("%sum_squares", "7")):
            with self.subTest(intermediate=intermediate):
                source = graph()
                source = source.replace(
                    "-> tensor<7x16xf32> {\n  %zero",
                    f"-> (tensor<7x16xf32>, tensor<{shape}xf32>) {{\n  %zero",
                ).replace(
                    "return %result : tensor<7x16xf32>",
                    f"return %result, {intermediate} : tensor<7x16xf32>, tensor<{shape}xf32>",
                )
                result, remarks = optimize(self.driver, source, 192)
                self.assertEqual(result.count("linalg.generic"), 3)
                self.assertIn("shared intermediate", remarks)

    def test_different_arithmetic_is_untouched(self):
        for wrong_graph in (
            graph().replace("constant 16.0", "constant 15.0"),
            graph().replace("arith.mulf %value, %value", "arith.addf %value, %value"),
            graph().replace("arith.mulf %unit, %gain", "arith.addf %unit, %gain"),
        ):
            with self.subTest(source=wrong_graph):
                result, remarks = optimize(self.driver, wrong_graph, 192)
                self.assertEqual(result.count("linalg.generic"), 3)
                self.assertIsNone(read_plan(remarks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default="build/rms-opt")
    args = parser.parse_args()
    RewriteTests.driver = args.driver
    unittest.main(argv=[__file__])
