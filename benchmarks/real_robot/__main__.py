"""Run the paper's RTC or ChunkResume + RTC executor with macbot 0.3.6.

Use a local seven-output π0.5 checkpoint and a matching macbot configuration.
By default macbot uses stand-in cameras and a fake arm. The real device
requires --hardware, an explicit gripper calibration and operator start.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np

from .executor import AsyncRTC


def make_executor(policy, observe, rate, log, *, resume, **options):
    """Measure guided latency after macbot has loaded and warmed up the policy."""
    if policy.kind != "pi05" or not policy.supports_rtc:
        raise ValueError("Expected a π0.5 policy with RTC support")
    frames, _ = observe()
    dummy = {key: np.zeros_like(frame) for key, frame in frames.items()}
    prefix = np.zeros((policy.H, 7), dtype=np.float32)
    start = time.perf_counter()
    policy(dummy, [0.0] * 7, leftover=prefix, delay=8)
    elapsed = time.perf_counter() - start
    return AsyncRTC(policy, observe, rate, log, resume=resume, latency_hint=elapsed, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="local macbot YAML for the task and camera framing")
    parser.add_argument("--policy", type=Path, required=True, help="local LeRobot pretrained_model directory")
    parser.add_argument("--method", required=True, choices=("rtc", "chunkresume+rtc"))
    parser.add_argument("--gripper", type=Path, help="calibrated binary gripper JSON")
    parser.add_argument("--grip-debounce", type=float, default=0.6, help="binary gripper release debounce in seconds")
    parser.add_argument(
        "--hardware", action="store_true", help="connect the configured reBot instead of using fake I/O"
    )
    args = parser.parse_args(argv)
    if not args.config.is_file() or not (args.policy / "config.json").is_file():
        parser.error("supply a local macbot config and checkpoint")
    if args.hardware and args.gripper is None:
        parser.error("--hardware requires --gripper with a calibrated file")
    if args.gripper is not None and not args.gripper.is_file():
        parser.error("gripper calibration file not found")
    if not np.isfinite(args.grip_debounce) or args.grip_debounce < 0:
        parser.error("invalid --grip-debounce")
    config = json.loads((args.policy / "config.json").read_text())
    shape = config.get("output_features", {}).get("action", {}).get("shape")
    if config.get("type") != "pi05" or shape != [7]:
        parser.error("expected a π0.5 checkpoint with six arm outputs and one gripper output")

    import macbot

    if macbot.__version__ != "0.3.6":
        parser.error("this adapter requires macbot 0.3.6")
    from macbot import cli
    from macbot.config import load
    from macbot.policy import runner

    cfg = load(args.config)
    if cfg["robot"]["type"] != "rebot_b601" or cfg["record"]["fps"] != 30:
        parser.error("expected a rebot_b601 configuration with 30 Hz observations")
    command = [
        "--config",
        str(args.config.resolve()),
        "run",
        "--policy",
        str(args.policy.resolve()),
        "--backend",
        "mlx",
        "--mode",
        "rtc",
        "--query-every",
        "15",
        "--rtc-horizon",
        "20",
        "--rtc-schedule",
        "exp",
        "--grip-lead",
        "0.35",
        "--grip-debounce",
        str(args.grip_debounce),
        "--no-browser",
    ]
    if args.gripper is not None:
        command.extend(["--gripper", str(args.gripper.resolve())])
    if not args.hardware:
        command.append("--fake")
    # macbot 0.3.6 binds the executor in runner.py. Scope the replacement to
    # this CLI invocation; keep macbot's normal camera and motor safety paths.
    original = runner.AsyncChunk
    try:
        runner.AsyncChunk = partial(make_executor, resume=args.method == "chunkresume+rtc")
        return cli.main(command)
    finally:
        runner.AsyncChunk = original


if __name__ == "__main__":
    raise SystemExit(main())
