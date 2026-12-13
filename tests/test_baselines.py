"""The baselines of ``benchmarks/baselines`` against the paper's implementation.

``fixtures/baselines.json`` holds, for every method, the steps at which the paper's
implementation queried the policy when it was fed the synthetic policy outputs of
:func:`synthetic_query`. The ports must query at exactly the same steps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.baselines import AAC, DVAC, PACE, TDHD, AutoHorizon, ChunkTrustAHS, ChunkTrustInter

ARMS = {"left": slice(0, 8), "right": slice(8, 16)}
STEPS = 400
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "baselines.json").read_text())


def synthetic_query(rng: np.random.Generator, length: int, n: int) -> dict:
    """A smooth bimanual chunk and the extra policy outputs that the baselines read."""
    chunk = np.cumsum(rng.normal(0, 0.02, (length, 16)), axis=0)
    chunk[:, [7, 15]] = (rng.random((1, 2)) > 0.5) * 1.0
    if rng.random() < 0.5:
        chunk[length // 2 :, 7] = 1.0 - chunk[length // 2 :, 7]
    spread = np.linspace(0.05, 2.0, length)[None, :, None] * rng.uniform(0.2, 3.0)
    samples = chunk[None] + rng.normal(0, 0.01, (n, length, 16)) * spread
    samples[0] = chunk
    other = chunk + rng.normal(0, 0.003, (length, 16)) * np.linspace(0.1, 3.0, length)[:, None] * rng.uniform(0.3, 2.0)
    velocity = rng.normal(0, 1, (10, length, 16)) * np.exp(-np.arange(length) / rng.uniform(5, 60))[None, :, None]
    scores = {arm: np.abs(rng.normal(0, 1, length)) * np.linspace(0.2, rng.uniform(1, 4), length) for arm in ARMS}
    logits = -np.abs(np.arange(length)[:, None] - np.arange(length)[None, :] * rng.uniform(0.3, 1.0)) / rng.uniform(
        1, 8
    )
    logits[:, int(rng.integers(5, length)) :] -= rng.uniform(0, 10)
    attention = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    f32 = np.float32
    return {
        "chunk": chunk.astype(f32),
        "samples": samples.astype(f32),
        "other": other.astype(f32),
        "velocity": velocity,
        "scores": scores,
        "attention": attention,
    }


class FakePolicy:
    def __init__(self, kind: str, seed: int):
        self.kind, self.seed, self.last = kind, seed, None

    def latent_samples(self, n, z_scale):
        return self.last["samples"]

    def perturbed_chunk(self, eps_img, eps_state):
        return self.last["other"]


def build(method: str, policy: FakePolicy):
    return {
        "pace": lambda: PACE(ARMS, 1e-4),
        "chunktrust_act": lambda: ChunkTrustInter(ARMS),
        "aac_act": lambda: AAC(ARMS, policy, n=20, alpha=0.12),
        "tdhd_act": lambda: TDHD(ARMS, policy, theta=0.037),
        "chunktrust_pi05": lambda: ChunkTrustAHS(ARMS, policy),
        "aac_pi05": lambda: AAC(ARMS, policy, n=10, alpha=0.06),
        "tdhd_pi05": lambda: TDHD(ARMS, policy, theta=0.004, ratio=2.0, s_min=5, s_max=25),
        "dvac": lambda: DVAC(ARMS),
        "autohorizon": lambda: AutoHorizon(ARMS),
    }[method]()


def query_steps(method: str, seed: int) -> list[int]:
    kind = "act" if method in ("pace", "chunktrust_act", "aac_act", "tdhd_act") else "pi05"
    length, n = (100, 20) if kind == "act" else (50, 10)
    rng, policy = np.random.default_rng(seed), FakePolicy(kind, seed)
    executor = build(method, policy)
    executor.reset()

    def query():
        out = policy.last = synthetic_query(rng, length, n)
        executor._samples, executor._other = out["samples"], out["other"]
        executor._velocity, executor._scores, executor._attention = out["velocity"], out["scores"], out["attention"]
        return out["chunk"]

    for _ in range(STEPS):
        executor.step(query)
    return [d.t for d in executor.decisions]


@pytest.mark.parametrize("method", sorted(FIXTURE["steps"]))
def test_matches_paper_implementation(method):
    probe = synthetic_query(np.random.default_rng(0), 50, 10)["chunk"]
    if not np.allclose(probe[:2, :3], np.asarray(FIXTURE["probe"]), atol=1e-6):
        pytest.skip("this numpy version draws a different random stream than the one the fixture was made with")
    for seed, expected in FIXTURE["steps"][method].items():
        assert query_steps(method, int(seed)) == expected, f"{method}, seed {seed}"
