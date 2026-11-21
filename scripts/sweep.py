"""Compare analytical residual traffic with plans emitted by rms-opt."""

import argparse
import csv
from pathlib import Path

from ir import graph, optimize, read_plan

SHAPES = ((7, 16), (32, 64), (128, 576))
BUDGETS = (32, 64, 128, 256, 512, 1024, 2304, 4096, 8192, 32768)


def record(driver, rows, width, budget):
    compiled, remarks = optimize(driver, graph(rows, width), budget)
    plan = read_plan(remarks)
    expected_rows = min(rows, budget // (width * 4))
    expected = (expected_rows, expected_rows * width * 4) if expected_rows else None
    if plan != expected:
        raise ValueError(f"Unexpected plan for {(rows, width, budget)}: {remarks}")
    if plan and f"memref<{expected_rows}x{width}xf32>" not in compiled:
        raise ValueError(f"Scratch allocation disagrees with plan: {remarks}")

    # Each residual is written by add and read by square-sum and scaling.
    # The model counts transfers to and from each logical storage class.
    # It omits tensors other than the residual, scalar state, caches and spills.
    baseline_bytes = 3 * rows * width * 4
    tile_rows, scratch_bytes = plan or (0, 0)
    return {
        "rows": rows,
        "width": width,
        "budget_bytes": budget,
        "tile_rows": tile_rows,
        "scratch_capacity_bytes": scratch_bytes,
        "baseline_residual_traffic_bytes": baseline_bytes,
        "scheduled_external_residual_bytes": 0 if plan else baseline_bytes,
        "scheduled_scratch_residual_bytes": baseline_bytes if plan else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", default="build/rms-opt")
    parser.add_argument("--output", type=Path, default=Path("out/sweep.csv"))
    args = parser.parse_args()

    data = [
        record(args.driver, rows, width, budget)
        for rows, width in SHAPES
        for budget in BUDGETS
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(f"Verified {len(data)} plans and wrote {args.output}")


if __name__ == "__main__":
    main()
