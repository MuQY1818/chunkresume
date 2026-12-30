"""Run one asynchronous DuoBench condition from the paper."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import closing
from functools import partial
from pathlib import Path

import numpy as np

from .. import device, methods, paper
from ..envs import DUOBENCH_TASKS, make_env
from ..run import load_policy
from .executor import AsyncExecutor
from .rtc import sample


def condition(spec: str, kind: str, delay: int) -> tuple[str, int]:
    short = paper.QUERY_EVERY[kind]
    allowed = {f"fixed:{short}": ("fixed", short), "chunkresume": ("chunkresume", short)}
    if kind == "act":
        allowed.update({"fixed:30": ("fixed", 30), f"fixed:{100 - delay}": ("fixed", 100 - delay)})
    else:
        allowed.update({"rtc": ("rtc", short), "chunkresume+rtc": ("chunkresume+rtc", short)})
    if spec not in allowed:
        raise ValueError(f"choose from {', '.join(allowed)} for {kind} at delay {delay}")
    return allowed[spec]


def run_episode(env, policy, executor, seed: int, extra_steps: int) -> dict:
    policy.torch.manual_seed(seed)
    np.random.seed(seed)
    obs = env.reset(seed)
    policy.reset(seed)
    executor.reset()
    max_steps = env.task.max_steps
    steps, done, started = 0, False, time.perf_counter()

    def predict(guidance):
        if guidance is None:
            return policy(obs)
        policy.sampler = partial(sample, guidance=guidance)
        try:
            return policy(obs)
        finally:
            policy.sampler = None

    while not done and steps < max_steps + extra_steps:
        obs, done = env.step(executor.step(predict, measured=obs.state))
        steps += 1
    success = bool(obs.success)
    return {
        "seed": seed,
        "success": success and steps <= max_steps,
        "success_any": success,
        "steps": steps,
        "queries": executor.n_queries,
        "arrivals": len(executor.decisions),
        "switches": executor.n_switches,
        "seconds": round(time.perf_counter() - started, 2),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=DUOBENCH_TASKS)
    parser.add_argument("--policy", required=True, choices=("act", "pi05"))
    parser.add_argument("--method", required=True, help="fixed:<steps>, chunkresume, rtc, or chunkresume+rtc")
    parser.add_argument("--delay", type=int, required=True, choices=(3, 6), help="inference latency in control steps")
    parser.add_argument("--seed", type=int, default=2200)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--extra-steps", type=int, default=300)
    parser.add_argument("--checkpoint", help="local policy directory (default: pinned paper checkpoint)")
    parser.add_argument("--tokenizer", help="local Gemma tokenizer directory for pi0.5")
    parser.add_argument("--device", default="auto", help="auto | cuda[:i] | musa[:i] | cpu")
    parser.add_argument("--out", type=Path, default=Path("results-asynchronous"))
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.extra_steps < 0:
        parser.error("--episodes must be positive and --extra-steps must be nonnegative")
    if not 0 <= args.seed < args.seed + args.episodes <= 2**32:
        parser.error("episode seeds must be between 0 and 4294967295")
    try:
        method, interval = condition(args.method, args.policy, args.delay)
        args.device = device.resolve(args.device)
    except (ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))

    with closing(make_env(args.task)) as env:
        policy = load_policy(args)
        executor_options = {}
        if method in ("chunkresume", "chunkresume+rtc"):
            executor_options = {
                "motion_unit": paper.MOTION_UNIT[(args.policy, "duobench")],
                "normalizer": methods.normalizer_of(policy),
                "tracked": env.joint_dims,
            }
        executor = AsyncExecutor(method, interval, args.delay, **executor_options)
        name = args.method.replace(":", "_")
        path = args.out / f"d{args.delay}" / args.policy / args.task / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as rows:
            for seed in range(args.seed, args.seed + args.episodes):
                result = run_episode(env, policy, executor, seed, args.extra_steps)
                result.update(
                    task=args.task,
                    policy=args.policy,
                    method=args.method,
                    delay=args.delay,
                    query_every=interval,
                    device=args.device,
                )
                rows.write(json.dumps(result) + "\n")
                rows.flush()
                print(
                    f"{args.task} {args.method} d={args.delay} seed {seed}: "
                    f"success={result['success']} steps={result['steps']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
