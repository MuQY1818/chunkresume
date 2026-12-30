"""Summarize result files: successes per task, totals, queries per episode, and the paired
95% interval of each method against ChunkResume (Newcombe's method for paired proportions).
Pair fixed:<s> with chunkresume:<s> in interval sweeps. The DuoBench main table
uses the unqualified chunkresume run as the reference for all fixed horizons.
Only shared (task, seed) pairs contribute to a difference, reported in episodes.
Asynchronous runs are grouped by delay. The pi0.5 contrast is method minus RTC.

    python -m benchmarks.summarize results/
    python -m benchmarks.summarize results-asynchronous/
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import median

if __package__:
    from . import paper
else:  # Also support python benchmarks/summarize.py results/
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks import paper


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
    runs = defaultdict(lambda: defaultdict(dict))  # (policy, benchmark, delay) -> method -> (task, seed) -> row
    for path in sorted(root.rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            group = row["policy"], paper.benchmark(row["task"]), row.get("delay", 0)
            runs[group][row["method"]][(row["task"], row["seed"])] = row
    return runs


def reference(method: str, methods: dict, policy: str, benchmark: str) -> str | None:
    """Choose a full ChunkResume run, never an ablation or an unrelated interval."""
    default = paper.QUERY_EVERY[policy]
    name, _, arg = method.partition(":")
    interval = default
    if name == "chunkresume":
        horizon, _, options = arg.partition(":")
        if not options:  # A full run is itself a reference.
            return None
        interval = int(horizon) if horizon else default
    elif name == "fixed":
        if benchmark == "duobench" and "chunkresume" in methods:
            return "chunkresume"
        interval = int(arg)

    explicit = f"chunkresume:{interval}"
    if explicit in methods:
        return explicit
    if interval == default and "chunkresume" in methods:
        return "chunkresume"
    return None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    for (policy, benchmark, delay), methods in sorted(load(args.root).items()):
        tasks = sorted({t for rows in methods.values() for t, _ in rows})
        width = max(18, max(map(len, methods)))
        reverse = delay > 0 and policy == "pi05"
        contrast = "method - reference" if reverse else "reference - method"
        label = f"{benchmark}, d={delay}" if delay else benchmark
        print(f"\n{policy} ({label})")
        print(
            f"{'method':{width}s}"
            + "".join(f"{t[:12]:>13s}" for t in tasks)
            + f"{'total':>9s}{'Q/ep':>7s}   {'reference':18s}   {contrast} (95% CI)"
            + ("; median step difference on joint successes" if delay else "")
        )
        for m, rows in sorted(methods.items()):
            per_task = [sum(r["success"] for (t, _), r in rows.items() if t == task) for task in tasks]
            n = len(rows)
            queries = sum(r["queries"] for r in rows.values()) / max(n, 1)
            line = f"{m:{width}s}" + "".join(f"{x:13d}" for x in per_task) + f"{sum(per_task):6d}/{n:<3d}{queries:6.0f}"
            ref = ("rtc" if m != "rtc" else None) if reverse else reference(m, methods, policy, benchmark)
            base = methods.get(ref, {})
            first, second = (rows, base) if reverse else (base, rows)
            shared = sorted(first.keys() & second.keys())
            if shared:
                cells = [(first[k]["success"], second[k]["success"]) for k in shared]
                a = sum(x and y for x, y in cells)
                b = sum(x and not y for x, y in cells)
                c = sum(y and not x for x, y in cells)
                diff, lo, hi = paired_interval(a, b, c, len(cells) - a - b - c)
                k = len(cells)
                line += f"   {ref:18s}   {diff * k:+.0f} ({lo * k:+.0f}, {hi * k:+.0f}) on {k}"
                if delay:
                    steps = [
                        first[key]["steps"] - second[key]["steps"]
                        for key in shared
                        if first[key]["success"] and second[key]["success"]
                    ]
                    line += f"; {median(steps):+.1f} steps on {len(steps)}" if steps else "; no joint successes"
            print(line)


if __name__ == "__main__":
    main()
