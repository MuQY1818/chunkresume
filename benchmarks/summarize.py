"""Summarize result files: successes per task, totals, queries per episode, and the paired
95% interval of each method against ChunkResume (Newcombe's method for paired proportions).

    python -m benchmarks.summarize results/
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path


def wilson(x: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def paired_interval(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Difference p1 - p2 of two paired success rates with its 95% interval.

    ``a`` both succeed, ``b`` only the first, ``c`` only the second, ``d`` neither.
    """
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        phi = 0.0
    elif a * d > b * c:
        phi = max(a * d - b * c - n / 2, 0) / sqrt(den)
    else:
        phi = (a * d - b * c) / sqrt(den)
    dl = sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0))
    du = sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0))
    return p1 - p2, p1 - p2 - dl, p1 - p2 + du


def load(root: Path) -> dict:
    runs = defaultdict(dict)  # (policy, method) -> {(task, seed): row}
    for path in sorted(root.rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            runs[(row["policy"], row["method"])][(row["task"], row["seed"])] = row
    return runs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    runs = load(args.root)
    for policy in sorted({p for p, _ in runs}):
        methods = sorted(m for p, m in runs if p == policy)
        tasks = sorted({t for m in methods for t, _ in runs[(policy, m)]})
        ours = runs.get((policy, next((m for m in methods if m.startswith("chunkresume")), "")), {})
        print(f"\n{policy}")
        print(
            f"{'method':18s}"
            + "".join(f"{t[:12]:>13s}" for t in tasks)
            + f"{'total':>9s}{'Q/ep':>7s}   ChunkResume - method"
        )
        for m in methods:
            rows = runs[(policy, m)]
            per_task = [sum(r["success"] for (t, _), r in rows.items() if t == task) for task in tasks]
            n = len(rows)
            queries = sum(r["queries"] for r in rows.values()) / max(n, 1)
            line = f"{m:18s}" + "".join(f"{x:13d}" for x in per_task) + f"{sum(per_task):6d}/{n:<3d}{queries:6.0f}"
            shared = sorted(set(rows) & set(ours))
            if ours and rows is not ours and shared:
                cells = [(ours[k]["success"], rows[k]["success"]) for k in shared]
                a = sum(x and y for x, y in cells)
                b = sum(x and not y for x, y in cells)
                c = sum(y and not x for x, y in cells)
                diff, lo, hi = paired_interval(a, b, c, len(cells) - a - b - c)
                k = len(cells)
                line += f"   {diff * k:+.0f} ({lo * k:+.0f}, {hi * k:+.0f}) on {k}"
            print(line)


if __name__ == "__main__":
    main()
