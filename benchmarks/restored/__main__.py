"""Generate DuoBench ACT phase-start points, replay interventions, and score paired traces."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

from benchmarks import methods

from .metrics import summary
from .replay import PHASE, Point, branch, capture, conditions, make_environment

SUITES = ("speed", "time", "gain", "pad")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_cmd = commands.add_parser("capture", help="generate at most one point per supplied seed")
    run_cmd = commands.add_parser("run", help="run all conditions of one experiment from each saved point")
    for command in (capture_cmd, run_cmd):
        command.add_argument("--task", required=True, choices=tuple(PHASE))
        command.add_argument("--checkpoint", help="local ACT checkpoint; defaults to the public paper revision")
        command.add_argument("--device", default="auto", help="ACT inference device (auto, cpu, cuda, or musa)")
        command.add_argument("--points", required=True, type=Path, help="directory for locally generated points")
    capture_cmd.add_argument("--seeds", required=True, nargs="+", type=int)
    run_cmd.add_argument("--suite", required=True, choices=SUITES)
    run_cmd.add_argument("--state-atol", type=float, default=1e-6, help="absolute replay state tolerance")
    run_cmd.add_argument("--out", required=True, type=Path, help="new JSONL file for branch traces")
    score_cmd = commands.add_parser("score", help="score a saved JSONL file without simulator dependencies")
    score_cmd.add_argument("--suite", required=True, choices=SUITES)
    score_cmd.add_argument("traces", type=Path)
    args = parser.parse_args(argv)

    if args.command == "score":
        with args.traces.open() as file:
            report = summary((json.loads(line) for line in file if line.strip()), args.suite)
        print(json.dumps(report, indent=2, allow_nan=False))
        return

    if args.command == "capture":
        if len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 2**32 for seed in args.seeds):
            parser.error("--seeds must be distinct integers in [0, 2**32)")
        args.points.mkdir(parents=True, exist_ok=True)
        if any((args.points / f"{args.task}-{seed}.npz").exists() for seed in args.seeds):
            parser.error("a requested point file already exists")
    else:
        if args.suite == "pad" and args.task != "transfer_gate":
            parser.error("the pad experiment requires --task transfer_gate")
        if not math.isfinite(args.state_atol) or args.state_atol < 0:
            parser.error("--state-atol must be finite and nonnegative")
        files = sorted(args.points.glob(f"{args.task}-*.npz"))
        if not files or args.out.exists():
            parser.error("run requires at least one matching point file and a new --out path")

    from benchmarks import device
    from benchmarks.run import load_policy

    args.policy = "act"
    args.tokenizer = None
    args.device = device.resolve(args.device)
    policy = load_policy(args)
    with closing(make_environment(args.task)) as env:
        if args.command == "capture":
            for seed in args.seeds:
                point = capture(env, policy, args.task, seed)
                if point is None:
                    print(f"{args.task} seed {seed}: no eligible phase query")
                else:
                    point.save(args.points / f"{args.task}-{seed}.npz")
                    print(f"{args.task} seed {seed}: saved query at step {point.step}")
            return

        plan = conditions(args.suite, args.task)
        executors = {
            condition.name: methods.build(condition.method, policy=policy, task=args.task, env=env)
            for condition in plan
        }
        with args.out.open("x") as file:
            for path in files:
                point = Point.load(path)
                if point.task != args.task:
                    raise ValueError(f"{path}: expected task {args.task}")
                rows = [branch(env, policy, executors[c.name], point, c, args.state_atol) for c in plan]
                file.write("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
                file.flush()
                print(f"{point.task} seed {point.seed}: completed {len(rows)} branches")


if __name__ == "__main__":
    main()
