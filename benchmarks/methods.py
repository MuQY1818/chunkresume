"""Build an executor from a method name.

``fixed:<s>``            restart every new chunk at its first action, query every s steps
``chunkresume[:<s>]``    ChunkResume with the paper settings (s defaults to the policy's short horizon)
baselines              the prior adaptive-horizon methods of Table I (see ``benchmarks/baselines``)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chunkresume import ChunkResume, FixedHorizon, MeanStd
from chunkresume.lerobot import action_normalizer

from . import paper

BASELINES = ("pace", "chunktrust", "aac", "tdhd", "autohorizon", "dvac")


def normalizer_of(policy):
    if hasattr(policy, "policy") and type(policy).__name__ == "OpenPIPolicy":
        stats = json.loads(next(Path(policy.checkpoint).glob("assets/*/*/norm_stats.json")).read_text())
        actions = stats["norm_stats"]["actions"]
        return MeanStd(np.asarray(actions["mean"][:14]), np.asarray(actions["std"][:14]))
    return action_normalizer(policy.checkpoint)


def build(spec: str, *, policy, task: str, env):
    name, _, arg = spec.partition(":")
    kind = getattr(policy, "kind", "pi0")
    if name == "fixed":
        return FixedHorizon(int(arg))
    if name == "chunkresume":
        return ChunkResume(
            int(arg) if arg else paper.QUERY_EVERY[kind],
            paper.MOTION_UNIT[(kind, paper.benchmark(task))],
            normalizer=normalizer_of(policy),
            tracked=env.joint_dims,
        )
    if name in BASELINES:
        from . import baselines

        return baselines.build(name, policy=policy, task=task, env=env)
    raise ValueError(f"unknown method {spec!r}")
