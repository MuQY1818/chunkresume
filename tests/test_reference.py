"""ChunkResume reproduces the reference implementation used for the paper, bit for bit.

Each fixture is a closed-loop run of the paper's research executor on a lagging
16-dimensional system of lagging joints: the chunks it received, the joint positions it
measured, the actions it sent and its decision at every query.
"""

from pathlib import Path

import numpy as np
import pytest

import chunkresume as cr

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.npz"))
JOINTS = list(range(0, 7)) + list(range(8, 15))


def replay(f):
    chunks = iter(f["chunks"])
    if str(f["spec"]) == "fixed":
        executor = cr.FixedHorizon(int(f["query_every"]))
    else:
        _, c, rule, *_ = str(f["spec"]).split(":")
        normalizer = (cr.MeanStd if str(f["norm"]) == "mean_std" else cr.Quantiles)(f["stat_a"], f["stat_b"])
        epsilon = float(rule[2:]) if rule.startswith("st") else None
        executor = cr.ChunkResume(
            int(f["query_every"]),
            float(f["motion_unit"]),
            normalizer=normalizer,
            tracked=JOINTS,
            c=float(c),
            epsilon=epsilon,
        )
    actions = np.stack([executor.step(lambda: next(chunks), measured=m) for m in f["measured"]])
    return executor, actions


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_matches_reference(path):
    f = np.load(path)
    executor, actions = replay(f)
    np.testing.assert_array_equal(actions, f["actions"])
    assert executor.n_queries == len(f["chunks"])
    if "switched" not in f:
        return
    decisions = executor.decisions
    assert [d.switched for d in decisions] == list(f["switched"])
    for d, j in zip(decisions, f["resume_index"]):
        if d.switched:
            assert d.resume_index == j
    for d, delta in zip(decisions[1:], f["delta"][1:]):
        assert (d.delta is None and np.isnan(delta)) or d.delta == delta
    if str(f["spec"]).split(":")[2] != "off":
        np.testing.assert_array_equal([d.lag for d in decisions], f["lag"])
        np.testing.assert_array_equal([d.r_track for d in decisions], f["r_track"])
