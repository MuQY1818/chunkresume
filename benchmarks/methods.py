"""Build an executor from a method name.

``fixed:<s>``                    restart every new chunk at its first action, query every s steps
``chunkresume[:<s>][:<options>]``  ChunkResume with the paper settings (s defaults to the policy's short
                                 horizon). Options override them, separated by commas, e.g.
                                 ``chunkresume::c=0`` or ``chunkresume:10:epsilon=none,fixed_index=4``
baselines                      the prior adaptive-horizon methods of the main comparison table
                               (see ``benchmarks/baselines``)

The ablation variants of the paper, with ``fixed:<s>`` as the restarting reference:

======================================  =====================================================
``chunkresume::c=0,epsilon=none``       resume at the aligned index at every query
``chunkresume::c=0``                    ... and cap the index under a load (no r_plan test)
``chunkresume::epsilon=none``           ChunkResume without the r_track test
``chunkresume::fixed_index=<j>``        a fixed resume index j (4 for ACT, 5 for pi0.5)
======================================  =====================================================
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


OPTIONS = {"c": float, "epsilon": float, "fixed_index": int, "max_shift": int, "window": int}


def parse_options(text: str) -> dict:
    """``"c=0,epsilon=none"`` -> ``{"c": 0.0, "epsilon": None}``."""
    options = {}
    for item in filter(None, text.split(",")):
        key, _, value = item.partition("=")
        if key not in OPTIONS:
            raise ValueError(f"unknown ChunkResume option {key!r}; choose from {sorted(OPTIONS)}")
        options[key] = None if value.lower() == "none" else OPTIONS[key](value)
    return options


def build(spec: str, *, policy, task: str, env):
    name, _, arg = spec.partition(":")
    kind = getattr(policy, "kind", "pi0")
    if name == "fixed":
        return FixedHorizon(int(arg))
    if name == "chunkresume":
        horizon, _, options = arg.partition(":")
        return ChunkResume(
            int(horizon) if horizon else paper.QUERY_EVERY[kind],
            paper.MOTION_UNIT[(kind, paper.benchmark(task))],
            normalizer=normalizer_of(policy),
            tracked=env.joint_dims,
            **parse_options(options),
        )
    if name in BASELINES:
        from . import baselines

        return baselines.build(name, policy=policy, task=task, env=env)
    raise ValueError(f"unknown method {spec!r}")
