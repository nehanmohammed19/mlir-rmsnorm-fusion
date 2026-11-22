"""Plot external residual traffic from the compiler's budget sweep."""

import argparse
import csv
from collections import defaultdict
from math import log2
from pathlib import Path

COLORS = ("#0e7490", "#a04b00", "#6937a5")


def draw(records):
    series = defaultdict(list)
    for record in records:
        series[record["rows"], record["width"]].append(record)
    ticks = sorted({record["budget_bytes"] for record in records})

    def x(budget):
        return 220 + 585 * (log2(budget) - log2(ticks[0])) / log2(ticks[-1] / ticks[0])

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="870" height="434"',
        '     viewBox="0 0 870 434" role="img" aria-labelledby="title desc">',
        '<title id="title">External residual traffic by scratch budget</title>',
        '<desc id="desc">Three workloads show external traffic dropping to zero '
        'when their scratch budget can hold one complete residual row.</desc>',
        '<rect width="870" height="434" rx="14" fill="#f5f7fa"/>',
        '<g font-family="system-ui, sans-serif" fill="#182538">',
        '<text x="24" y="42" font-size="24" font-weight="700">External residual traffic</text>',
        '<text x="24" y="68" font-size="14">Analytical estimate by workload and scratch budget</text>',
    ]
    for tick in ticks:
        position = x(tick)
        lines.append(f'<path d="M {position:.1f} 96 V 349" stroke="#d9e0ea"/>')
        label = f"{tick / 1024:g}K" if tick >= 1024 else str(tick)
        lines.append(
            f'<text x="{position:.1f}" y="370" font-size="11" text-anchor="middle">{label}</text>'
        )
    for index, ((rows, width), values) in enumerate(series.items()):
        top = 109 + index * 84
        bottom = top + 40
        ordered = sorted(values, key=lambda record: record["budget_bytes"])
        peak = ordered[0]["baseline_residual_traffic_bytes"]
        path = []
        for record in ordered:
            px = x(record["budget_bytes"])
            py = bottom - 40 * record["scheduled_external_residual_bytes"] / peak
            path.append((px, py))
        steps = f"M {path[0][0]:.1f} {path[0][1]:.1f}"
        for px, py in path[1:]:
            steps += f" H {px:.1f} V {py:.1f}"
        color = COLORS[index % len(COLORS)]
        lines.extend(
            [
                f'<text x="24" y="{top + 18}" font-size="15" font-weight="700">{rows} × {width}</text>',
                f'<text x="24" y="{bottom}" font-size="12">{peak / 1024:g} KiB baseline</text>',
                f'<path d="{steps}" stroke="{color}" stroke-width="3" fill="none"/>',
            ]
        )
        lines.extend(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.3" fill="{color}"/>'
            for px, py in path
        )
    lines.extend(
        [
            '<text x="510" y="399" font-size="14" text-anchor="middle">Scratch budget (bytes, log scale)</text>',
            '<text x="24" y="420" font-size="12">Each panel spans zero to the workload’s unfused traffic.</text>',
            "</g>",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("svg", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        records = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    args.svg.parent.mkdir(parents=True, exist_ok=True)
    args.svg.write_text(draw(records), encoding="utf-8")
