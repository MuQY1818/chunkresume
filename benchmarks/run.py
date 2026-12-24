"""Run one method on one task and write one JSON line per episode.

Examples::

    # ChunkResume with ACT on DuoBench (paper settings)
    python -m benchmarks.run --task transfer_gate --policy act --method chunkresume --seed 2200 --episodes 50

    # fixed horizons of the main comparison table (Table 3 of the paper)
    python -m benchmarks.run --task transfer_gate --policy act --method fixed:10
    python -m benchmarks.run --task transfer_gate --policy act --method fixed:100

Episodes continue up to ``--extra-steps`` past the benchmark step limit so that
speed and success can be scored separately; ``success`` in the output counts
only successes within the limit.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from . import device, methods, paper
from .envs import ALOHA_TASKS, DUOBENCH_TASKS, make_env


def load_policy(args):
    from .policies import LeRobotPolicy, OpenPIPolicy

    if args.policy == "pi0":
        return OpenPIPolicy(args.checkpoint or paper.checkpoint("pi0", args.task))
    image_size = None if args.task in ALOHA_TASKS else (224, 224)
    checkpoint = args.checkpoint or paper.checkpoint(args.policy, args.task)
    policy = LeRobotPolicy(checkpoint, device=args.device, tokenizer=args.tokenizer, image_size=image_size)
    if policy.kind != args.policy:
        raise ValueError(f"checkpoint contains {policy.kind!r}, expected --policy {args.policy}")
    return policy


def run_episode(env, policy, executor, seed: int, max_steps: int, extra_steps: int) -> dict:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    obs = env.reset(seed)
    policy.reset(seed)
    executor.reset()
    steps, done, started = 0, False, time.perf_counter()
    while not done and steps < max_steps + extra_steps:
        action = executor.step(lambda obs=obs: policy(obs), measured=obs.state)
        obs, done = env.step(action)
        steps += 1
    success = bool(obs.success)
    return {
        "seed": seed,
        "success": success and steps <= max_steps,
        "success_any": success,
        "steps": steps,
        "queries": executor.n_queries,
        "switches": executor.n_switches,
        "seconds": round(time.perf_counter() - started, 2),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=[*DUOBENCH_TASKS, *ALOHA_TASKS])
    parser.add_argument("--policy", required=True, choices=["act", "pi05", "pi0"])
    parser.add_argument(
        "--method", required=True, help="fixed:<s> | chunkresume[:<s>] | " + " | ".join(methods.BASELINES)
    )
    parser.add_argument("--seed", type=int, default=2200)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--extra-steps", type=int, default=300)
    parser.add_argument("--checkpoint", help="policy directory (default: the paper checkpoint, see paper.py)")
    parser.add_argument("--tokenizer", help="local Gemma tokenizer for pi0.5 (the checkpoint names a gated repo)")
    parser.add_argument(
        "--device", default="auto", help="ACT and pi05: auto (default) | cuda[:i] | musa[:i] (torch_musa) | cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.episodes < 1 or args.extra_steps < 0:
        parser.error("--episodes must be positive and --extra-steps must be nonnegative")
    if not 0 <= args.seed < args.seed + args.episodes <= 2**32:
        parser.error("episode seeds must be between 0 and 4294967295")
    if (args.policy, paper.benchmark(args.task)) not in paper.MOTION_UNIT:
        parser.error(f"{args.policy} is not available for {args.task}")
    if args.policy == "pi0" and args.device != "auto":
        parser.error("pi0 uses OpenPI/JAX; omit --device (PyTorch only)")
    try:
        methods.parse_method(args.method, args.policy)
    except ValueError as exc:
        parser.error(f"--method: {exc}")
    if args.policy != "pi0":
        try:
            args.device = device.resolve(args.device)
        except (ValueError, ImportError, RuntimeError) as exc:
            parser.error(f"--device: {exc}. See benchmarks/README.md for setup.")
        print(f"{args.policy} inference device: {args.device}", flush=True)

    with closing(make_env(args.task)) as env:
        policy = load_policy(args)
        executor = methods.build(args.method, policy=policy, task=args.task, env=env)
        out = args.out / args.policy / args.task / f"{args.method.replace(':', '_')}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as rows:
            for seed in range(args.seed, args.seed + args.episodes):
                result = run_episode(env, policy, executor, seed, env.task.max_steps, args.extra_steps)
                result.update(task=args.task, policy=args.policy, method=args.method)
                if args.policy != "pi0":
                    result["device"] = args.device
                rows.write(json.dumps(result) + "\n")
                rows.flush()
                print(
                    f"{args.task} {args.method} seed {seed}: success={result['success']} steps={result['steps']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
