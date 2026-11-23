"""Save before-and-after compiler IR for two scratch budgets."""

import argparse
from pathlib import Path

from ir import graph, optimize, read_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", default="build/rms-opt")
    parser.add_argument("--output", type=Path, default=Path("out/demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    original = graph()
    (args.output / "original.mlir").write_text(original)
    for budget in (64, 192):
        optimized, remarks = optimize(args.driver, original, budget)
        plan = read_plan(remarks)
        if plan is None:
            raise RuntimeError(remarks)
        rows, scratch = plan
        path = args.output / f"fused-{budget}.mlir"
        path.write_text(optimized)
        print(f"{budget} B budget → {rows} rows/tile, {scratch} B scratch → {path}")


if __name__ == "__main__":
    main()
