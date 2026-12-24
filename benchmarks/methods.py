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
import math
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
        if value.lower() == "none" and key in ("epsilon", "fixed_index"):
            options[key] = None
            continue
        number = OPTIONS[key](value)
        minimum = 1 if key == "window" else 0
        if not math.isfinite(number) or number < minimum:
            raise ValueError(f"{key} must be finite and >= {minimum}")
        options[key] = number
    return options


def parse_method(spec: str, kind: str) -> tuple[str, dict]:
    """Check a method before starting a simulator or loading model weights."""
    name, _, arg = spec.partition(":")
    if name == "fixed":
        if not arg.isdecimal():
            raise ValueError("expected fixed:<steps>, e.g. fixed:10")
        params = {"query_every": int(arg)}
    elif name == "chunkresume":
        horizon, _, options = arg.partition(":")
        params = {"query_every": int(horizon) if horizon else paper.QUERY_EVERY[kind], **parse_options(options)}
    elif spec in BASELINES:
        if (kind == "pi0" and spec != "pace") or (kind == "act" and spec in ("autohorizon", "dvac")):
            raise ValueError(f"{spec} is not available for {kind}")
        return name, {}
    else:
        raise ValueError(f"unknown method {spec!r}")
    if params["query_every"] < 1:
        raise ValueError("query interval must be >= 1")
    return name, params


def build(spec: str, *, policy, task: str, env):
    kind = getattr(policy, "kind", "pi0")
    name, params = parse_method(spec, kind)
    if name == "fixed":
        return FixedHorizon(**params)
    if name == "chunkresume":
        return ChunkResume(
            motion_unit=paper.MOTION_UNIT[(kind, paper.benchmark(task))],
            normalizer=normalizer_of(policy),
            tracked=env.joint_dims,
            **params,
        )
    from . import baselines

    return baselines.build(name, policy=policy, task=task, env=env)
